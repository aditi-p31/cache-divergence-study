"""Recount the results in this folder. No GPU and no packages needed.

python3 recount.py                    count what changed in both rounds
python3 recount.py PATH/same-seed     also compare with SimpleDirect's published replies
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def texts(rows):
    return [row["answer"] for row in rows]


def changed(first, second):
    return [i for i, (a, b) in enumerate(zip(first, second)) if a != b]


rounds = []
for name in ("round-1", "round-2"):
    answers = json.loads((HERE / name / "report.json").read_text(encoding="utf-8"))["answers"]
    on, off = ([texts(rows) for rows in answers[side]] for side in ("on", "off"))
    rounds.append((on, off))
    moved = changed(on[0], on[1])
    done = [i for i in moved if all(answers["on"][k][i]["finish_reason"] == "stop" for k in (0, 1))]
    print(f"{name}: {len(on[0])} questions")
    print("  caching on, first pass against caching off:", len(changed(on[0], off[0])))
    print("  caching on, first pass against second:     ", len(moved))
    print("  caching on, second pass against third:     ", len(changed(on[1], on[2])))
    print("  caching off, between passes:               ", len(changed(off[0], off[1])), len(changed(off[0], off[2])))
    print("  cached prompt tokens in each pass, on:     ", [sum(r["cached_tokens"] for r in rows) for rows in answers["on"]])
    print("  changed, and both replies finished:        ", len(done))
print("both rounds identical:", rounds[0] == rounds[1])

on = rounds[0][0]
for i in (2, 102):
    print(f"\ndoc {i}\n  first pass:  {on[0][i][-95:]!r}\n  second pass: {on[1][i][-95:]!r}")

if len(sys.argv) > 1:
    print("\nSecond pass of doc 2 against SimpleDirect's Granite 4.1 8B replies:")
    for path in sorted((Path(sys.argv[1]) / "short-series/replies").glob("series-*/*.jsonl")):
        rows = {r["doc"]: r["text"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        if rows[2] == on[1][2]:
            print(f"  {path.parent.name}/{path.stem}: the same reply, all {len(rows[2])} characters")
