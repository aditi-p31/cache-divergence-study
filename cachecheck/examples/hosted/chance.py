#!/usr/bin/env python3
"""Measure how often llm-cachecheck-hosted reports a difference that is only chance.

  python3 chance.py                     (all tables, 1000 runs for each line)
  python3 chance.py --runs 50           (a quick look)

Nothing is sent. The whole command runs, but the function that would open a
connection is replaced by a stand-in in this process. No key is used. The
stand-in has a prompt cache, reports honest usage numbers and answers yes or no.

Each run is made with the second test of the command (--confirm, the default). What
one test alone would have given is read from the same run, so both columns are
about the same first test.

First table: with probability RATE an answer is no instead of yes. This has no
link to the cache, so every exit 1 is a false alarm. Two possible answers are
the hardest case, because calls that vary then often agree by chance.
  one test      the exit code with --no-confirm
  second test   the exit code with --confirm
  exact         the same share for exit 1 from the formula, not measured

Second table: only some prompts vary and all others always give one answer. The
steady prompts keep the run above the 80% rule, so this is the worst case for
false alarms. After it comes the largest exact share for any number of such
prompts, first with one rate for all of them, then from a search in which each
prompt has a rate of its own.

Gate table: the settings, what they cost and their largest exact share.

Own prompts table: the largest exact share for more probes, with the second test.

Last table: in a share of the probes every hit gets another answer than every
miss. That is a true difference. RATE is chance on top of it.

The numbers depend only on --seed. Run it from a copy of the repository.
Standard library only.
"""

import argparse
import contextlib
import io
import json
import math
import os
import random
import sys
import tempfile
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import hosted  # noqa: E402

RATES, NUMBERS, REPEATS = (0.5, 0.2, 0.1, 0.02), (5, 10), (2, 3, 5)
VARYING, MIXED_RATES = (1, 2, 3), (0.5, 0.2)      # prompts that vary, for the second table
SHARES = (1.0, 0.5, 0.1)     # of the probes, for the third table
CHANCE_ON_TOP = (0.0, 0.02, 0.1)
OWN = (5, 10, 20, 50, 100)      # probes, for the table of own prompts


class StandIn:
    """An Anthropic-shaped model with a prompt cache. Answers one run, then is thrown away."""

    def __init__(self, seed, rate, share=0.0, varying=None):
        self.random, self.rate, self.share = random.Random(seed), rate, share
        self.cache, self.differs, self.calls = set(), {}, 0
        self.varying, self.prompts = varying, []    # None: every prompt varies

    def reply(self, body):
        self.calls += 1
        prompt = json.dumps(body["messages"])
        size, read, write = len(prompt.split()), 0, 0
        if "cache_control" in body:
            if prompt in self.cache:
                read = size - 1
            else:
                write = size
                self.cache.add(prompt)
        if prompt not in self.differs:
            self.differs[prompt] = self.random.random() < self.share
        first = body["messages"][0]
        if first not in self.prompts:
            self.prompts.append(first)
        no = self.random.random() < self.rate and (
            self.varying is None or self.prompts.index(first) < self.varying)
        if read and self.differs[prompt]:
            no = not no
        return {"id": "msg_%d" % self.calls, "type": "message", "role": "assistant",
                "model": body["model"], "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "no" if no else "yes"}],
                "usage": {"input_tokens": size - read - write, "output_tokens": 1,
                          "cache_creation_input_tokens": write, "cache_read_input_tokens": read}}


def one_run(folder, seed, rate, share, n, repeats, varying=None):
    """Returns (exit code with a second test, exit code of one test)."""
    server, out = StandIn(seed, rate, share, varying), os.path.join(folder, "report.json")

    def once(client, url, raw):
        return 200, {}, json.dumps(server.reply(json.loads(raw.decode("ascii")))).encode("ascii")

    argv = ["--provider", "anthropic", "--model", "stand-in", "--base-url", "http://127.0.0.1:9",
            "--key-env", "CHANCE_KEY", "--n", str(n), "--repeats", str(repeats),
            "--prompt-tokens", "1", "--pause", "0", "--out", out, "--yes"]
    with mock.patch.object(hosted.Client, "once", once), \
            mock.patch.dict(os.environ, {"CHANCE_KEY": "not-a-real-key"}), \
            contextlib.redirect_stdout(io.StringIO()):
        code = hosted.main(argv)
    with open(out, encoding="utf-8") as fh:
        report = json.load(fh)
    # Without the second test a difference that was not confirmed would have been exit 1.
    return code, 1 if "difference_not_confirmed" in report["issues"] else code


def shares(seed, runs, rate, share, n, repeats, varying=None):
    """Share of runs with exit 0, 1 and 2: ([with a second test], [with one test])."""
    two, one = [0, 0, 0], [0, 0, 0]
    with tempfile.TemporaryDirectory() as folder:
        for i in range(runs):
            name = "%s/%s/%s/%d/%d/%d" % (seed, rate, share, n, repeats, i)
            name += "" if varying is None else "/%d" % varying
            code, single = one_run(folder, name, rate, share, n, repeats, varying)
            two[code] += 1
            one[single] += 1
    return [c / runs for c in two], [c / runs for c in one]


def exact_false_alarm(rates, repeats, confirm=False):
    """Chance of exit 1 with two possible answers and no link to the cache. One rate per probe."""
    need = hosted.probes_needed(len(rates))
    # Chance of each number of valid probes: all runs, and those where no difference counts.
    every, none = [1.0], [1.0]
    for rate in rates:
        same = (1 - rate) ** (2 * repeats) + rate ** (2 * repeats)      # one answer on all calls
        differ = 2 * (1 - rate) ** repeats * rate ** repeats    # misses one answer, hits the other
        # A second test with the same two answers: the same K misses and K hits once more.
        found = 2 * ((1 - rate) * rate) ** (2 * repeats) if confirm else differ
        bad = 1 - same - differ
        every = [x * bad + y * (same + differ) for x, y in zip(every + [0], [0] + every)]
        none = [x * bad + y * (same + differ - found) for x, y in zip(none + [0], [0] + none)]
    return sum(every[need:]) - sum(none[need:])


def largest_false_alarm(n, repeats, confirm=False):
    """(share of exit 1, prompts that vary, their rate): the largest over all these mixes."""
    return max((exact_false_alarm([i / 100] * v + [0] * (n - v), repeats, confirm), v, i / 100)
               for v in range(1, n + 1) for i in range(1, 51))


def largest_for_many(n, repeats):
    """The share of largest_false_alarm with a second test, by a sum that is faster."""
    need, best = hosted.probes_needed(n), 0.0
    for rate in (i / 100 for i in range(1, 51)):
        same = (1 - rate) ** (2 * repeats) + rate ** (2 * repeats)
        differ = 2 * ((1 - rate) * rate) ** repeats
        valid, found = same + differ, 2 * ((1 - rate) * rate) ** (2 * repeats)
        for v in range(1, n + 1):       # v prompts vary, and j of them give a valid probe
            best = max(best, sum(
                math.comb(v, j) * (1 - valid) ** (v - j) * (valid ** j - (valid - found) ** j)
                for j in range(max(0, need - n + v), v + 1)))
    return best


def search_own_rates(seed, n, repeats, confirm=False, starts=8):
    """The largest share found when each prompt has a rate of its own. A search, not a proof.

    From random starts it changes one rate at a time, by steps of 0.01, while that helps."""
    pick, best = random.Random("%s/%d/%d/%s" % (seed, n, repeats, confirm)), 0.0
    for _ in range(starts):
        rates, value, better = [pick.randrange(51) / 100 for _ in range(n)], 0.0, True
        while better:
            better = False
            for i in range(n):
                top, rate = max((exact_false_alarm(rates[:i] + [j / 100] + rates[i + 1:], repeats,
                                                   confirm), j / 100) for j in range(51))
                if top > value + 1e-12:
                    rates[i], value, better = rate, top, True
        best = max(best, value)
    return best


def cost(n, repeats, confirm):
    """The plan of the command for the built-in Anthropic probes."""
    args, probes = hosted.parse(["--provider", "anthropic", "--model", "m", "--n", str(n),
                                 "--repeats", str(repeats),
                                 "--confirm" if confirm else "--no-confirm"])
    return hosted.make_plan(args, probes)


def gate_table(numbers_of_probes, repeats_values):
    """Rows (n, repeats, confirm, calls, calls with every second test, input tokens, share)."""
    rows = []
    for n in numbers_of_probes:
        for repeats in repeats_values:
            for confirm in (False, True):
                plan = cost(n, repeats, confirm)
                rows.append((n, repeats, confirm, plan["calls"],
                             plan["calls"] + plan["second_test_calls_at_most"],
                             plan["input_tokens_estimate"],
                             largest_false_alarm(n, repeats, confirm)[0]))
    return sorted(rows, key=lambda row: (row[3], row[4]))


def percent(values):
    return " | ".join("%.1f%%" % (100 * v) for v in values)


def numbers(kind):
    return lambda text: [kind(part) for part in text.split(",")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--seed", default="2026", help="any text (default 2026)")
    ap.add_argument("--runs", type=int, default=1000, help="runs for each line (default 1000)")
    ap.add_argument("--rates", type=numbers(float), default=RATES, metavar="A,B")
    ap.add_argument("--n", type=numbers(int), default=NUMBERS, metavar="A,B")
    ap.add_argument("--repeats", type=numbers(int), default=REPEATS, metavar="A,B")
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs must be 1 or more")
    print("Seed %s, %d runs for each line.\n" % (args.seed, args.runs))
    print("No link to the cache: every exit 1 is a false alarm\n")
    columns = ("| exit 0 | one test: exit 1 | one test: exit 2 | one test: exact exit 1 | "
               "second test: exit 1 | second test: exit 2 | second test: exact exit 1 |")

    def line(start, rate, n, repeats, rates, varying=None):
        two, one = shares(args.seed, args.runs, rate, 0.0, n, repeats, varying)
        print("%s | %d | %d | %s | %.2f%% | %s | %.3f%% |" % (
            start, n, repeats, percent(one), 100 * exact_false_alarm(rates, repeats),
            percent(two[1:]), 100 * exact_false_alarm(rates, repeats, True)), flush=True)

    print("| Rate | --n | --repeats " + columns)
    print("|" + "---|" * 10)
    for n in args.n:
        for repeats in args.repeats:
            for rate in args.rates:
                line("| %s" % rate, rate, n, repeats, [rate] * n)
    print("\nNo link to the cache, and only some prompts vary: every exit 1 is a false alarm\n")
    print("| Prompts that vary | Rate | --n | --repeats " + columns)
    print("|" + "---|" * 11)
    for n in args.n:
        for repeats in args.repeats:
            for varying in VARYING:
                for rate in MIXED_RATES:
                    if varying < n:
                        line("| %d of %d | %s" % (varying, n, rate), rate, n, repeats,
                             [rate] * varying + [0] * (n - varying), varying)
    print("\nThe largest exact exit 1 for any number of prompts that vary, at one rate up to 0.5, "
          "and from a search with a rate of its own for each prompt\n")
    print("| --n | --repeats | one test | prompts that vary | rate | own rates | second test | "
          "prompts that vary | rate | own rates |")
    print("|" + "---|" * 10)
    for n in args.n:
        for repeats in range(hosted.MIN_REPEATS, hosted.MAX_REPEATS + 1):
            cells = []
            for confirm in (False, True):
                top, varying, rate = largest_false_alarm(n, repeats, confirm)
                cells.append("%.3f%% | %d | %s | %.3f%%" % (
                    100 * top, varying, rate,
                    100 * search_own_rates(args.seed, n, repeats, confirm)))
            print("| %d | %d | %s |" % (n, repeats, " | ".join(cells)), flush=True)
    print("\nWhat a setting costs, with the built-in Anthropic probes, and its largest exact "
          "exit 1\n")
    print("| --n | --repeats | second test | calls | calls if every probe differs | "
          "input tokens, about | largest exit 1 | at most 1% |")
    print("|" + "---|" * 8)
    for n, repeats, confirm, calls, most, tokens, top in gate_table(args.n, args.repeats):
        print("| %d | %d | %s | %d | %d | %d | %.3f%% | %s |" % (
            n, repeats, "yes" if confirm else "no", calls, most, tokens, 100 * top,
            "yes" if top <= 0.01 else "no"))
    print("\nThe largest exact exit 1 with the second test, for more probes at one rate up to 0.5\n")
    several = range(hosted.MIN_REPEATS, hosted.MAX_REPEATS + 1)
    print("| --n |" + "".join(" --repeats %d |" % k for k in several))
    print("|" + "---|" * (1 + len(several)))
    for n in OWN:
        print("| %d |" % n + "".join(" %.3f%% |" % (100 * largest_for_many(n, k))
                                     for k in several), flush=True)
    print("| for each prompt that varies, at most |" + "".join(
        " %.3f%% |" % (100 * 2 * 0.25 ** (2 * k)) for k in several))
    print("\nA true difference on every hit, in a share of the probes\n")
    print("Each cell is exit 1 with a second test, found / exit 1 with one test, found / exit 0, "
          "missed.\n")
    print("| Probes that differ | --n | --repeats |" + "".join(
        " rate %s |" % rate for rate in CHANCE_ON_TOP))
    print("|" + "---|" * (3 + len(CHANCE_ON_TOP)))
    for n in args.n:
        for repeats in args.repeats:
            for share in SHARES:
                cells = [shares(args.seed, args.runs, rate, share, n, repeats)
                         for rate in CHANCE_ON_TOP]
                print("| %d%% | %d | %d | %s |" % (round(100 * share), n, repeats, " | ".join(
                    "%.1f%% / %.1f%% / %.1f%%" % (100 * two[1], 100 * one[1], 100 * two[0])
                    for two, one in cells)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
