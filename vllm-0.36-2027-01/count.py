"""Count the changed replies in the saved vLLM 0.36.0 runs. Run: python3 count.py"""
import json


def runs(name):
    with open(name, encoding="utf-8") as fh:
        return {(r["mode"], r["round"]): {x["id"]: x for x in r["rows"]} for r in json.load(fh)["runs"]}


def changed(a, b, ids):
    return "%d of %d" % (sum(a[i]["text"] != b[i]["text"] for i in ids), len(ids))


for name, title in (("default", "Default"), ("invariant", "VLLM_BATCH_INVARIANT=1")):
    off, on = runs(name + "-off.json"), runs(name + "-on.json")
    fresh, hit = off["alone", 1], on["alone", 1]
    reused = [i for i in hit if hit[i]["cached"]]
    print(title)
    print("  One at a time, cache off against a cache hit")
    print("    three sentences:", changed(fresh, hit, [i for i in reused if "-explained-" in i]))
    print("    one number:     ", changed(fresh, hit, [i for i in reused if "-short-" in i]))
    if ("alone", 2) in off:
        print("  One at a time, cache off, run twice:", changed(fresh, off["alone", 2], list(fresh)))
    for label, one in (("off", off), ("on", on)):
        together = [changed(one["alone", 1], one[key], list(fresh)) for key in sorted(one) if key[0] == "together"]
        print("  Cache %s, one at a time against 32 together:" % label, ", ".join(together))
