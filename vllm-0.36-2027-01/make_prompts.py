"""Write 128 invented prompts: 4 long stock lists, 32 questions about each. make_prompts.py OUT.jsonl

The answer to every question stands only in the shared list. If the stored list is damaged, the number comes
out wrong, so the known answer shows it. Fixed seed, standard library only. One row per line for
`llm-cachecheck repeat`, which keeps "group" and "expect_answer" to itself.
"""
import json
import random
import sys

SITES = ("Alder", "Birch", "Cedar", "Maple")
GOODS = ("staplers", "blue folders", "desk lamps", "paper trays", "notebooks", "scissors", "tape rolls", "markers",
         "door signs", "cable ties", "mouse pads", "label sheets", "pen cups", "clipboards", "envelopes", "batteries")


def build():
    rng, rows = random.Random(6756), []
    for site in SITES:
        shelves = ["%s%02d" % (row, n) for row in "ABCDEFGH" for n in range(1, 11)]
        stock = {s: (rng.randint(11, 49), rng.choice(GOODS)) for s in shelves}
        text = "%s building, stock list. Each line gives a shelf, a count and the goods.\n" % site
        text += "\n".join("%s: %d %s" % (s, *stock[s]) for s in shelves)
        text += "\nAnswer questions from this list only."
        one, two = rng.sample(shelves, 16), [rng.sample(shelves, 2) for _ in range(16)]
        for n in range(16):
            a, (b, c) = one[n], two[n]
            short = "How many items are on shelf %s? Reply with the number only." % a
            explained = ("Write three sentences for the site manager about shelves %s and %s: what they hold, which one you "
                         "would restock first and why, and how many items the two shelves hold together. Then end with one "
                         "line of the form Answer: <number>, where the number is that total." % (b, c))
            for group, ask, want, limit in (("short", short, stock[a][0], 16),
                                            ("explained", explained, stock[b][0] + stock[c][0], 256)):
                rows.append({"id": "%s-%s-%02d" % (site.lower(), group, n + 1), "group": group, "expect_answer": str(want),
                             "request": {"messages": [{"role": "system", "content": text}, {"role": "user", "content": ask}],
                                         "max_tokens": limit}})
    return rows


if __name__ == "__main__":
    with open(sys.argv[1], "x", encoding="utf-8", newline="\n") as out:
        out.writelines(json.dumps(row) + "\n" for row in build())
    print("Wrote %d prompts to %s" % (len(build()), sys.argv[1]))
