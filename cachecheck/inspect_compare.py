"""Compare two Inspect AI runs of one task: which grades and answers changed?

  llm-cachecheck compare cache-on.eval cache-off.eval

Run it in the environment where you run inspect eval. The first run used the
prompt cache and the second did not. The order does not matter. With --again
and a second run of each, it also shows which grades change by themselves.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from . import MIN_VALID_SHARE, __version__
else:
    from cachecheck import MIN_VALID_SHARE, __version__

GUIDE = "https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/INSPECT.md"
# Not needed here, and a large part of a log. Older versions of Inspect have no such option.
HEAVY = {"events_data", "store", "attachments", "messages", "metadata", "timelines"}
GRADES = {"C": 1.0, "P": 0.5, "I": 0.0, "N": 0.0}
SHOWN = 12
# Settings of the run that turn the prompt cache or its counters on and off, or only name an address.
SWITCHES = {"enable_prefix_caching", "no_enable_prefix_caching", "enable_prompt_tokens_details",
            "disable_radix_cache", "enable_cache_report", "cache_prompt", "host", "port", "api_key"}
# These settings can change an answer by themselves. For a verdict about the cache they must be equal.
OTHER_CAUSES = ("model.", "generate.", "task_args.", "task.", "scorer.", "limit.", "role.")
LIMITS = ("message_limit", "token_limit", "turn_limit", "time_limit", "working_limit", "cost_limit", "max_samples")
# A sample can reach these in the same way in both runs. Time and a person at the keyboard are chance.
FAIR_LIMITS = {"context", "message", "token", "turn"}
NOT_COMPARED = (
    ("in_one_run_only", "are in one run only"), ("other_input", "have another input"),
    ("other_request", "were asked with another first request"), ("invalidated", "were marked invalid in Inspect"),
    ("unfinished", "did not finish"), ("stopped", "were stopped by a time limit, a budget or by hand"),
    ("inspect_response_cache", "hold answers from Inspect's own response cache"),
    ("no_model_call", "hold no call to the tested model"), ("no_cache_count", "have no cached token count"))


class Problem(ValueError):
    """A plain sentence. It never holds a prompt or an answer."""


def is_log(path):
    """Tell an Inspect log or a folder of logs from a CacheCheck report."""
    if not str(path):
        return False
    path = Path(path)
    try:
        if path.is_dir():
            return True
        if path.suffix == ".eval":
            return True
        if path.suffix != ".json" or not path.is_file():
            return False
        with path.open("rb") as stream:
            head = stream.read(4096)
        return b'"eval"' in head and b'"status"' in head and b'"version"' in head
    except OSError:
        return False


def find(path):
    path = Path(path)
    if path.is_dir():
        logs = sorted(p for p in path.iterdir() if p.is_file() and is_log(p))
        if len(logs) != 1:
            raise Problem("The folder %s has %s. Name one log file." % (
                path, "%d Inspect logs" % len(logs) if logs else "no Inspect log"))
        return logs[0]
    if not path.is_file():
        raise Problem("There is no file %s." % path)
    if not is_log(path):
        raise Problem("%s is not an Inspect log. Give two logs, or two CacheCheck reports." % path)
    return path


def same_form(value):
    """1, 1.0 and true are one grade. So are two results that are not a number."""
    if isinstance(value, (bool, int, float)):
        return float(value) if math.isfinite(value) else str(float(value))
    if isinstance(value, dict):
        return {str(k): same_form(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [same_form(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(same_form(value), ensure_ascii=False, sort_keys=True, default=str)
                          .encode("utf-8", "surrogatepass")).hexdigest()


def plain(value):
    return value.model_dump(mode="json", exclude_none=True) if hasattr(value, "model_dump") else value


def asked(content):
    """The input without the random IDs that Inspect gives to each message."""
    if isinstance(content, str):
        return digest(content)
    return digest([{k: v for k, v in plain(m).items() if k != "id"} for m in content])


def request(event):
    """The messages and tools of one call, without the random IDs."""
    rows = []
    for m in event.input:
        parts = m.content if isinstance(m.content, str) else [plain(p) for p in m.content]
        calls = [[c.function, c.arguments] for c in getattr(m, "tool_calls", None) or []]
        rows.append([m.role, parts, calls])
    return digest([rows, [plain(t) for t in getattr(event, "tools", None) or []]])


def is_grade(value):
    """Inspect stores "not a number" when a sample could not be graded."""
    if isinstance(value, dict):
        return all(is_grade(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(is_grade(v) for v in value)
    return value is not None and value == value


def written(output):
    """What the model wrote in one reply: text, reasoning and tool calls, without random IDs."""
    turns = []
    for choice in output.choices:
        message = choice.message
        parts = message.content
        if not isinstance(parts, str):
            parts = [[getattr(p, k, None) for k in ("type", "text", "reasoning")] for p in parts]
        turns.append([parts, [[c.function, c.arguments] for c in message.tool_calls or []]])
    return turns


def model_calls(events):
    """Split the calls of a sample into (calls that made the answer, calls that graded it)."""
    solving, grading, parents, grading_spans = [], [], {}, set()
    for event in events:
        if event.event == "span_begin":
            parents[event.id] = event.parent_id
            if event.type in ("scorers", "scorer") or event.parent_id in grading_spans:
                grading_spans.add(event.id)
        elif event.event == "model" and not event.error and not event.pending:
            # Logs from before Inspect recorded the origin still have the spans.
            origin = getattr(event, "origin", None)
            is_grade = origin == "scorer" if origin else event.span_id in grading_spans
            (grading if is_grade else solving).append(event)
    return solving, grading


def cached(event):
    usage = event.output.usage if event.output else None
    return usage.input_tokens_cache_read if usage else None


def numbered(scorers):
    """Two scorers may have one name. Inspect then calls them match, match1 and so on."""
    seen, table = {}, {}
    for s in scorers or []:
        count = seen[s.name] = seen.get(s.name, -1) + 1
        table[s.name + (str(count) if count else "")] = s.options or {}
    return table


def role(models):
    """A model with a role, such as the one that grades, without the switches of its cache."""
    rows = []
    for m in models if isinstance(models, (list, tuple)) else [models]:
        m = plain(m)
        if isinstance(m, dict):
            m = [m.get("model"), [{k: v for k, v in (m.get(part) or {}).items() if k not in SWITCHES}
                                  for part in ("config", "args")]]
        rows.append(m)
    return digest(rows)


def settings(header):
    """Every setting of a run in one flat table. Only the names are ever printed."""
    spec, plan, table = header.eval, header.plan, {}
    groups = dict(model=spec.model_args, task_args=spec.task_args, package=spec.packages,
                  generate=dict(plain(spec.model_generate_config) or {}, **(plain(plan.config) or {})),
                  limit={k: getattr(spec.config, k, None) for k in LIMITS},
                  scorer=numbered(getattr(spec, "scorers", None)),
                  role={k: role(v) for k, v in (getattr(spec, "model_roles", None) or {}).items()},
                  task=dict(version=getattr(spec, "task_version", None),
                            solver=digest([[s.solver, s.params] for s in getattr(plan, "steps", None) or []]),
                            solver_args=getattr(spec, "solver_args", None),
                            sandbox=plain(getattr(spec, "sandbox", None))))
    for group, values in groups.items():
        for key, value in (values or {}).items():
            if value is not None:
                table["%s.%s" % (group, key)] = same_form(value)
    table.update({"server address": spec.model_base_url, "epochs": spec.config.epochs,
                  "code revision": digest(plain(getattr(spec, "revision", None))), "model name": spec.model})
    return table


def other_cause(name, a, b):
    """Can this difference change an answer without the cache?"""
    if not name.startswith(OTHER_CAUSES):
        return False
    if name.startswith("scorer.") and (a is None or b is None):
        return False        # only scorers that both runs have are compared
    if name.partition(".")[2] in SWITCHES:
        return False
    if name == "generate.extra_body":
        a, b = ({k: v for k, v in (x or {}).items() if k not in ("cache_prompt", "cache_salt")} for x in (a, b))
    return a != b


class Run:
    def __init__(self, path):
        self.path = find(path)
        try:
            from inspect_ai.log import read_eval_log, read_eval_log_samples
        except ImportError:
            raise Problem("Inspect AI is not installed here. Install CacheCheck in the environment where you run "
                          "inspect eval:  pip install llm-cachecheck") from None
        try:
            header = read_eval_log(str(self.path), header_only=True)
            self.model = header.eval.model
            try:
                self.samples = self.read(read_eval_log_samples(str(self.path), all_samples_required=False,
                                                               exclude_fields=HEAVY))
            except TypeError:
                self.samples = self.read(read_eval_log_samples(str(self.path), all_samples_required=False))
        except Problem:
            raise
        except Exception as exc:
            raise Problem("Inspect cannot read %s (%s). Is the log complete, and is this Inspect version new "
                          "enough for it?" % (self.path, type(exc).__name__)) from None
        self.status, self.settings = header.status, settings(header)
        self.task, self.dataset = header.eval.task, header.eval.dataset.name
        self.id = getattr(header.eval, "eval_id", None)

    def read(self, samples):
        found = {}
        for s in samples:
            key = (str(s.id), s.epoch)
            if key in found:
                raise Problem("Two samples in %s have the ID %s. Give each its own ID." % (self.path, key[0]))
            found[key] = self.sample(s)
        return found

    def sample(self, sample):
        solving, grading = model_calls(sample.events or [])
        own = [e for e in solving if self.model == e.model or self.model.endswith("/" + e.model)]
        reads = [cached(e) for e in own]
        limit = getattr(getattr(sample, "limit", None), "type", None)
        problem = None
        if sample.error or not sample.output or not sample.output.choices:
            problem = "unfinished"
        elif getattr(sample, "invalidation", None):
            problem = "invalidated"
        elif limit and limit not in FAIR_LIMITS:
            problem = "stopped"
        elif any(e.cache == "read" for e in solving):
            problem = "inspect_response_cache"
        elif not own:
            problem = "no_model_call"
        return dict(
            asked=digest([asked(sample.input), sample.target, sample.choices,
                          getattr(sample, "files", None), getattr(sample, "setup", None)]), problem=problem,
            request=digest([request(own[0]) if own else None, plain(getattr(sample, "sandbox", None))]),
            answer=digest([[written(e.output) for e in solving if e.output],
                           sample.output.completion if sample.output else None]),
            scores={name: score.value for name, score in (sample.scores or {}).items() if is_grade(score.value)},
            # A count above zero proves reuse. Zero counts only if no call left its count out.
            reused=sum(r for r in reads if r) or (None if None in reads else 0),
            grader_reused=any(cached(e) for e in grading))


def number(value):
    """A grade as a number, only to say which side did better."""
    if isinstance(value, (bool, int, float)):
        return float(value) if math.isfinite(value) else None
    return GRADES.get(value) if isinstance(value, str) else None


def natural(name):
    return [(0, int(part), "") if part.isdigit() else (1, 0, part) for part in re.split(r"(\d+)", name) if part]


def names(keys, several):
    return ["%s (epoch %d)" % key if several else key[0] for key in sorted(keys, key=lambda k: (natural(k[0]), k[1]))]


def same_model(a, b):
    """The provider in front of the name may differ, for example vllm/ORG/NAME and openai-api/local/ORG/NAME."""
    a, b = (m.split("/")[2 if m.startswith("openai-api/") else 1:] or [m] for m in (a, b))
    short = min(len(a), len(b))
    return a[-short:] == b[-short:]


def check_same(runs):
    first = runs[0]
    for other in runs[1:]:
        for what, a, b, same in (("task", first.task, other.task, first.task == other.task),
                                 ("dataset", first.dataset, other.dataset, first.dataset == other.dataset),
                                 ("model", first.model, other.model, same_model(first.model, other.model))):
            if not same:
                raise Problem("These runs do not use the same %s: %s and %s." % (what, a, b))
    for run in runs:
        if run.status != "success":
            raise Problem("%s did not finish (status: %s). Finish the run first, for example with "
                          "inspect eval-retry." % (run.path, run.status))
    ids = [r.id or str(r.path.resolve()) for r in runs]
    if len(set(ids)) != len(ids) or len({r.path.resolve() for r in runs}) != len(runs):
        raise Problem("Two of these files hold the same run. Give a separate run for each.")


def reuse(run, keys):
    return sum(bool(run.samples[k]["reused"]) for k in keys)


def exposure(on, off, keys):
    """Do the logs prove that one run used the cache and the other did not? None if they do."""
    for run in (on, off):
        if all(run.samples[k]["reused"] is None for k in keys):
            return ("%s holds no cache counts, so nobody can tell if the cache was used. For vLLM add "
                    "-M enable_prompt_tokens_details=true to inspect eval." % run.path)
    if not reuse(on, keys):
        if any(r.samples[k]["reused"] is None for r in (on, off) for k in keys):
            return "Neither run reports reuse and some cache counts are missing. The logs cannot confirm cache use."
        return "The cache was not used in either run. These logs say nothing about caching."
    if reuse(off, keys):
        return ("The cache was used in both runs (%d and %d samples). It was not switched off, even if a flag "
                "says so." % (reuse(on, keys), reuse(off, keys)))
    return None


def kind_of_change(a, b, name, skip):
    """Why does this grade differ between the two runs of a pair? None if it is the same."""
    if digest(a["scores"][name]) == digest(b["scores"][name]):
        return None
    if a["answer"] == b["answer"]:
        return "grader_used_cache" if a["grader_reused"] or b["grader_reused"] else "scorer_changed_alone"
    return "changed" if skip or a["reused"] else "changed_without_reuse"


def compare(paths, again=None, scorer=None, skip=False):
    runs = [Run(p) for p in list(paths) + list(again or [])]
    check_same(runs)
    pairs = [runs[:2], runs[2:]] if again else [runs]
    differ = sorted({k for r in runs for k in set(runs[0].settings) | set(r.settings)
                     if runs[0].settings.get(k) != r.settings.get(k)})
    causes = sorted({k for r in runs for k in differ
                     if other_cause(k, runs[0].settings.get(k), r.settings.get(k))})

    everything = set.union(*(set(r.samples) for r in runs))
    left_out = {name: 0 for name, _ in NOT_COMPARED}
    usable = []
    for key in everything:
        rows = [r.samples.get(key) for r in runs]
        if None in rows:
            reason = "in_one_run_only"
        elif len({row["asked"] for row in rows}) > 1:
            reason = "other_input"
        else:
            reason = next((row["problem"] for row in rows if row["problem"]), None)
            # A solver can build another prompt from the same input, for example with shuffled choices.
            if not reason and not skip and len({row["request"] for row in rows}) > 1:
                reason = "other_request"
        if reason:
            left_out[reason] += 1
        else:
            usable.append(key)

    def none_left():
        return Problem("No sample can be compared. " + " ".join(
            "%d %s." % (left_out[name], words) for name, words in NOT_COMPARED if left_out[name]) + (
            " These settings differ: %s." % some(causes) if causes else ""))
    if not usable:
        raise none_left()

    cache_problem = None
    if not skip:
        # The first of each pair is the run with the cache, whatever order the person used.
        pairs = [p if reuse(p[0], usable) >= reuse(p[1], usable) else p[::-1] for p in pairs]
        cache_problem = next(filter(None, (exposure(*p, usable) for p in pairs)), None)
        if cache_problem is None:
            counted = [k for k in usable if all(r.samples[k]["reused"] is not None for r in runs)]
            left_out["no_cache_count"] = len(usable) - len(counted)
            usable = counted
            if not usable:
                raise none_left()
            cache_problem = next(filter(None, (exposure(*p, usable) for p in pairs)), None)
    on, off = pairs[0]

    scorers = sorted(set.intersection(*(set.union(*(set(r.samples[k]["scores"]) for k in usable)) for r in runs)))
    in_some = set.union(*(set(r.samples[k]["scores"]) for r in runs for k in usable))
    if scorer is not None:
        if scorer not in scorers:
            raise Problem("These logs do not share a scorer %s. They share: %s." % (
                scorer, ", ".join(scorers) or "none"))
        scorers = [scorer]

    several = any(key[1] > 1 for key in everything)
    text = {k for k in usable if all(a.samples[k]["answer"] != b.samples[k]["answer"] for a, b in pairs)}
    results, once, unsure = [], set(), set()
    for name in scorers:
        groups = {g: set() for g in ("changed", "changed_by_itself", "scorer_changed_alone", "grader_used_cache",
                                     "changed_without_reuse", "without_score")}
        better = worse = 0
        for key in usable:
            if any(name not in r.samples[key]["scores"] for r in runs):
                groups["without_score"].add(key)
                continue
            if again and any(digest(pairs[0][i].samples[key]["scores"][name]) !=
                             digest(pairs[1][i].samples[key]["scores"][name]) for i in (0, 1)):
                groups["changed_by_itself"].add(key)
                continue
            kinds = [kind_of_change(a.samples[key], b.samples[key], name, skip) for a, b in pairs]
            if kinds[0] is None:
                continue
            # With --again both pairs differ in the same way here. Each pair has to be a real change.
            kind = next((k for k in kinds if k != "changed"), "changed")
            groups[kind].add(key)
            if kind == "changed":
                a, b = number(on.samples[key]["scores"][name]), number(off.samples[key]["scores"][name])
                if a is not None and b is not None:
                    better, worse = better + (a > b), worse + (a < b)
        graded = [k for k in usable if k not in groups["without_score"]]
        sums = []
        for run in (on, off):
            values = [number(run.samples[k]["scores"][name]) for k in graded]
            sums.append(None if None in values or not values else
                        dict(sum=round(sum(values), 6), right_or_wrong=set(values) <= {0, 1}))
        results.append(dict(scorer=name, samples_graded=len(graded), samples=names(groups["changed"], several),
                            better_with_cache=better, worse_with_cache=worse,
                            with_cache=sums[0], without_cache=sums[1], **{g: len(v) for g, v in groups.items()}))
        once |= groups["changed"]
        unsure |= groups["changed_by_itself"] | groups["scorer_changed_alone"] | groups["changed_without_reuse"] | groups[
            "grader_used_cache"]

    status, code, reason = "no_result", 2, None
    needed = MIN_VALID_SHARE * len(everything)
    if cache_problem:
        reason = cache_problem
    elif causes and not skip:
        reason = ("More than the cache differs between these runs: %s. Use the same settings for both." % some(causes))
        cache_problem = reason
    elif not scorers:
        reason = "These logs share no scorer with a grade. What the model wrote changed in %d of %d samples." % (
            len(text), len(usable))
    elif once:
        status, code = "changed", 1
    elif unsure:
        if any(r["grader_used_cache"] for r in results):
            reason = ("The model that grades used a cache too and gave another grade to the same answer. Turn the "
                      "cache off for the grader, then compare again.")
        elif skip:
            reason = "Some grades changed, but they also change by themselves. See above."
        else:
            reason = "Some grades changed, but the cache for the answers cannot be the reason. See above."
    elif len(usable) < needed or any(r["samples_graded"] < needed for r in results):
        reason = "Too few samples can be compared. See above."
    elif not skip and any(reuse(p[0], usable) < MIN_VALID_SHARE * len(usable) for p in pairs):
        reason = ("Only %d of %d samples used the cache. That is too few to say that it changes nothing."
                  % (min(reuse(p[0], usable) for p in pairs), len(usable)))
    else:
        status, code = "same", 0
    return dict(schema_version=1, tool="llm-cachecheck", tool_version=__version__, source="inspect_logs",
                status=status, exit_code=code, reason=reason, task=on.task, model=on.model, repeated=bool(again),
                cache_checked=not skip, can_skip=bool(cache_problem), samples=len(usable),
                answers_changed=len(text), answers_changed_samples=names(text, several), scorers=results,
                scorers_in_one_run_only=sorted(in_some - set.intersection(
                    *(set.union(*(set(r.samples[k]["scores"]) for k in usable)) for r in runs))),
                samples_with_reuse=[reuse(r, usable) for p in pairs for r in p],
                samples_without_cache_count=[sum(r.samples[k]["reused"] is None for k in usable)
                                             for p in pairs for r in p],
                files=[r.path.name for p in pairs for r in p], not_compared=left_out,
                settings_that_differ=differ, other_possible_causes=causes)


def some(items):
    return ", ".join(items[:SHOWN]) + (" and %d more" % (len(items) - SHOWN) if len(items) > SHOWN else "")


def result(total, samples):
    if total is None:
        return "not a number"
    if total["right_or_wrong"]:
        return "%d of %d right" % (total["sum"], samples)
    return "%.4g on average" % (total["sum"] / samples)


def cache_summary(hits, missing, total):
    if missing == total:
        return "cache use unknown, no counts reported"
    if missing:
        return "cache used in %d of %d measured samples, %d unknown" % (hits, total - missing, missing)
    return "cache used in %d samples" % hits


def show(r):
    skip = not r["cache_checked"]
    missing = r.get("samples_without_cache_count", [0] * len(r["files"]))
    sides = ("first run", "second run") if skip else ("with the cache", "without the cache")
    side_note = "in the first run" if skip else "with the cache"
    if not skip and (any(missing) or r["can_skip"]):
        # Without a valid cache comparison, hits alone cannot explain a grade difference.
        sides = ("run A", "run B")
        side_note = "in run A"
    print("%s, %s, %d samples\n" % (r["task"], r["model"], r["samples"]))
    for i, name in enumerate(r["files"]):
        summary = cache_summary(r["samples_with_reuse"][i], missing[i], r["samples"])
        print("  %-18s %s (%s)" % (sides[i % 2], name, summary))
    for s in r["scorers"]:
        print("\nScorer %s" % s["scorer"])
        for total, side in zip((s["with_cache"], s["without_cache"]), sides):
            print("  %-18s %s" % (side, result(total, s["samples_graded"])))
        print("  %-18s %d%s" % ("grade changed", s["changed"],
                                "   samples " + some(s["samples"]) if s["samples"] else ""))
        if s["better_with_cache"] or s["worse_with_cache"]:
            print("  %-18s %d better, %d worse %s" % ("", s["better_with_cache"], s["worse_with_cache"],
                                                     side_note))
        for key, words in (("changed_by_itself", "changed between two runs with the same settings, so not counted"),
                           ("scorer_changed_alone", "same answer but another grade: the scorer itself is not stable"),
                           ("grader_used_cache", "same answer but another grade, and the grading model used a cache too"),
                           ("changed_without_reuse", "changed with no confirmed reuse" if any(missing)
                            else "changed, but nothing was reused for them, so not the cache"),
                           ("without_score", "have no grade in one of the runs, so not counted")):
            if s[key]:
                print("  %-18s %d %s" % ("", s[key], words))
    print("\nWhat the model wrote changed in %d of %d samples%s" % (
        r["answers_changed"], r["samples"],
        ": %s." % some(r["answers_changed_samples"]) if r["answers_changed"] else "."))
    for key, words in NOT_COMPARED:
        if r["not_compared"][key]:
            print("Not compared: %d samples %s." % (r["not_compared"][key], words))
    if r["scorers_in_one_run_only"]:
        print("Not compared: scorers in one run only: %s." % some(r["scorers_in_one_run_only"]))
    if r["settings_that_differ"]:
        print("Settings that differ: %s" % some(r["settings_that_differ"]))
    print()
    if r["status"] == "no_result":
        print("NO RESULT. " + r["reason"])
        if r["cache_checked"] and r["can_skip"]:
            print("To compare the grades all the same, add --skip-hit-check.")
        return
    if r["status"] == "same":
        print("No grade changed.%s" % ("" if skip else " The cache was used in %d of %d samples." % (
            r["samples_with_reuse"][0], r["samples"])))
        if r["answers_changed"]:
            print("The wording did change in %d. For these grades it made no difference." % r["answers_changed"])
    else:
        count = len({name for s in r["scorers"] for name in s["samples"]})
        print("%d of %d samples changed grade%s." % (count, r["samples"], " both times" if r["repeated"] else ""))
    if r["other_possible_causes"]:
        print("These settings differ too and can be the reason: %s." % some(r["other_possible_causes"]))
    elif r["status"] == "changed" and not r["repeated"]:
        print("Is it chance? Run both again and add:  --again SECOND-ON.eval SECOND-OFF.eval")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="llm-cachecheck compare", description=__doc__, allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Exit code: 0 no grade changed, 1 at least one changed, 2 no result.\n"
                                        "Guide: " + GUIDE)
    ap.add_argument("logs", nargs=2, metavar="LOG", help="an Inspect log, or a folder with one log")
    ap.add_argument("--again", nargs=2, metavar="LOG", help="a second run of each")
    ap.add_argument("--scorer", metavar="NAME", help="look at this scorer only")
    ap.add_argument("--skip-hit-check", action="store_true",
                    help="compare two runs that differ in something else, such as the server version. Without it, "
                         "the logs must prove that only the cache was on in one run and off in the other")
    ap.add_argument("--json", action="store_true", help="print the result as JSON, for scripts")
    args = ap.parse_args(argv)
    try:
        report = compare(args.logs, args.again, args.scorer, args.skip_hit_check)
    except Problem as exc:
        report = dict(schema_version=1, tool="llm-cachecheck", tool_version=__version__, source="inspect_logs",
                      status="no_result", exit_code=2, reason=str(exc))
        if args.json:
            print(json.dumps(report, sort_keys=True, allow_nan=False))
        else:
            print("NO RESULT. " + str(exc))
        return 2
    if args.json:
        print(json.dumps(report, sort_keys=True, allow_nan=False))
    else:
        show(report)
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
