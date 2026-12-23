# Do you get the same answer every time?

You ran the same test several times. This check counts how many answers changed from run to run. It also shows if only the first run was different, which can happen while the cache is still empty. It works for rankings and for labels, such as "accept" or "reject".

## Try it

From the `cachecheck` folder, without a model:

```sh
python3 stability.py check examples/stability/plan.json examples/stability/observations.jsonl --locations
```

The example has two questions and four runs:

| Question | Run 1 | Run 2 | Run 3 | Run 4 |
|---|---|---|---|---|
| search | **A C B** | A B C | A B C | A B C |
| route | north | north | **south** | north |

Both changed, so `changed_probes` is 2. The first changed only in run 1 (`first_only`), the second once later (`later_outlier`).

## Use your own results

Write down what you asked in `plan.json`:

```json
{
  "passes": 2,
  "probes": [
    {"id": "p1", "candidates": ["a", "b", "c"]},
    {"id": "p2", "labels": ["accept", "reject"]}
  ]
}
```

Put one line per answer in `observations.jsonl`:

```jsonl
{"id": "p1", "pass": 1, "ranking": ["b", "c", "a"]}
{"id": "p1", "pass": 2, "ranking": ["b", "a", "c"]}
{"id": "p2", "pass": 1, "label": "accept"}
{"id": "p2", "pass": 2, "label": "accept"}
```

Then run `llm-cachecheck-stability check plan.json observations.jsonl`.

| Exit code | Meaning |
|---|---|
| 0 | Every answer stayed the same. |
| 1 | At least one answer changed. |
| 2 | An answer is missing or could not be read. |

The check shows that answers change, not why. To test if the cache is the cause, use [matched pairs](CONTROLS.md).

**More:** [all fields, failed answers, the Python interface and limits](reference/STABILITY.md)
