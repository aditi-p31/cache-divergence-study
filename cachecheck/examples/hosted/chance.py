#!/usr/bin/env python3
"""Measure how often llm-cachecheck-hosted reports a difference that is only chance.

  python3 chance.py                     (all tables, 1000 runs for each line)
  python3 chance.py --runs 50           (a quick look)

Nothing is sent. The whole command runs, but the function that would open a
connection is replaced by a stand-in in this process. No key is used. The
stand-in has a prompt cache, reports honest usage numbers and answers yes or no.

First table: with probability RATE an answer is no instead of yes. This has no
link to the cache, so every exit 1 is a false alarm. Two possible answers are
the hardest case, because calls that vary then often agree by chance.
  old    the outcome if a difference came before the coverage rule
  new    the exit code of the command
  exact  the same share for exit 1 under the new rule, from the formula, not measured

Second table: only some prompts vary and all others always give one answer. The
steady prompts keep the run above the 80% rule, so this is the worst case for
false alarms. After it comes the largest exact share for any number of such
prompts.

Third table: in a share of the probes every hit gets another answer than every
miss. That is a true difference. RATE is chance on top of it.

The numbers depend only on --seed. Run it from a copy of the repository.
Standard library only.
"""

import argparse
import contextlib
import io
import json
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
    """Returns (exit code of the command, exit code of the old order)."""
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
    # The old order: any valid probe that differs won, whatever the coverage.
    return code, 1 if report["summary"]["probes_diverged"] else code


def shares(seed, runs, rate, share, n, repeats, varying=None):
    """Share of runs with exit 0, 1 and 2: ([new], [old])."""
    new, old = [0, 0, 0], [0, 0, 0]
    with tempfile.TemporaryDirectory() as folder:
        for i in range(runs):
            name = "%s/%s/%s/%d/%d/%d" % (seed, rate, share, n, repeats, i)
            name += "" if varying is None else "/%d" % varying
            code, before = one_run(folder, name, rate, share, n, repeats, varying)
            new[code] += 1
            old[before] += 1
    return [c / runs for c in new], [c / runs for c in old]


def exact_false_alarm(rates, repeats):
    """Chance of exit 1 with two possible answers and no link to the cache. One rate per probe."""
    need = hosted.probes_needed(len(rates))
    # Chance of each number of valid probes: all of them, and those runs where none differs.
    every, none = [1.0], [1.0]
    for rate in rates:
        same = (1 - rate) ** (2 * repeats) + rate ** (2 * repeats)      # one answer on all calls
        differ = 2 * (1 - rate) ** repeats * rate ** repeats    # misses one answer, hits the other
        bad = 1 - same - differ
        every = [x * bad + y * (same + differ) for x, y in zip(every + [0], [0] + every)]
        none = [x * bad + y * same for x, y in zip(none + [0], [0] + none)]
    return sum(every[need:]) - sum(none[need:])


def largest_false_alarm(n, repeats):
    """(share of exit 1, prompts that vary, their rate): the largest over all these mixes."""
    return max((exact_false_alarm([i / 100] * v + [0] * (n - v), repeats), v, i / 100)
               for v in range(1, n + 1) for i in range(1, 51))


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
    print("| Rate | --n | --repeats | old exit 0 | old exit 1 | old exit 2 | new exit 0 | "
          "new exit 1 | new exit 2 | exact exit 1 |")
    print("|" + "---|" * 10)
    for n in args.n:
        for repeats in args.repeats:
            for rate in args.rates:
                new, old = shares(args.seed, args.runs, rate, 0.0, n, repeats)
                print("| %s | %d | %d | %s | %s | %.2f%% |" % (
                    rate, n, repeats, percent(old), percent(new),
                    100 * exact_false_alarm([rate] * n, repeats)), flush=True)
    print("\nNo link to the cache, and only some prompts vary: every exit 1 is a false alarm\n")
    print("| Prompts that vary | Rate | --n | --repeats | exit 0 | exit 1 | exit 2 | "
          "exact exit 1 |")
    print("|" + "---|" * 8)
    for n in args.n:
        for repeats in args.repeats:
            for varying in VARYING:
                for rate in MIXED_RATES:
                    if varying < n:
                        new = shares(args.seed, args.runs, rate, 0.0, n, repeats, varying)[0]
                        print("| %d of %d | %s | %d | %d | %s | %.2f%% |" % (
                            varying, n, rate, n, repeats, percent(new), 100 * exact_false_alarm(
                                [rate] * varying + [0] * (n - varying), repeats)), flush=True)
    print("\nThe largest exact exit 1 for any number of prompts that vary, at one rate up to 0.5\n")
    print("| --n | --repeats | largest exit 1 | prompts that vary | rate |")
    print("|" + "---|" * 5)
    for n in args.n:
        for repeats in range(hosted.MIN_REPEATS, hosted.MAX_REPEATS + 1):
            top, varying, rate = largest_false_alarm(n, repeats)
            print("| %d | %d | %.2f%% | %d | %s |" % (n, repeats, 100 * top, varying, rate))
    print("\nA true difference on every hit, in a share of the probes\n")
    print("Each cell is exit 1, found / exit 0, missed. The rest is exit 2.\n")
    print("| Probes that differ | --n | --repeats |" + "".join(
        " rate %s |" % rate for rate in CHANCE_ON_TOP))
    print("|" + "---|" * (3 + len(CHANCE_ON_TOP)))
    for n in args.n:
        for repeats in args.repeats:
            for share in SHARES:
                cells = [shares(args.seed, args.runs, rate, share, n, repeats)[0]
                         for rate in CHANCE_ON_TOP]
                print("| %d%% | %d | %d | %s |" % (round(100 * share), n, repeats, " | ".join(
                    "%.1f%% / %.1f%%" % (100 * c[1], 100 * c[0]) for c in cells)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
