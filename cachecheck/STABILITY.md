# Do you get the same answer every time?

You ran the same test several times. This check counts how many answers changed from run to run. It also shows if only the first run was different, which can happen while the cache is still empty. It works for saved text replies, rankings and labels such as "accept" or "reject".

## Try it

This works in any folder, without a model:

```sh
pip install llm-cachecheck
llm-cachecheck stability demo
```

The report is JSON on one line. It is about two questions and four runs:

| Question | Run 1 | Run 2 | Run 3 | Run 4 |
|---|---|---|---|---|
| search | **A C B** | A B C | A B C | A B C |
| route | north | north | **south** | north |

Both changed, so `changed_probes` is 2. The first changed only in run 1 (`first_only`), the second once later (`later_outlier`).

## Check saved text directly

If you already have the replies, keep them on your machine. Say which items you expected
and how many times you ran each one. For example, save this as `plan.json`.

```json
{"passes":3,"probes":[{"id":"p1","text":true}]}
```

Save these three runs as `replies.jsonl`.

```jsonl
{"id":"p1","pass":1,"text":"Use the east entrance."}
{"id":"p1","pass":2,"text":"Use the west entrance."}
{"id":"p1","pass":3,"text":"Use the east entrance."}
```

Run `llm-cachecheck stability check plan.json replies.jsonl --locations`.
Expect exit 1 and groups `[1,2,1]`. One item changed. Two of its three comparisons disagree.
With more items, a pairwise percentage alone can hide which ones keep changing.

Text comparison is exact, including spaces and newlines. A blank reply makes the result
inconclusive. Treat truncated replies as invalid before running the check. The report omits
the text. Keep both the input and the optional positions private. See the
[limits and interpretation](reference/STABILITY.md#saved-text).

## Use your own rankings or labels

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

Then run `llm-cachecheck stability check plan.json observations.jsonl`.

| Exit code | Meaning |
|---|---|
| 0 | Every answer stayed the same. |
| 1 | At least one answer changed. |
| 2 | An answer is missing or could not be read. |

When results are missing, add [`--change-range`](reference/STABILITY.md#how-much-could-missing-results-matter) to bound how many questions could change if every gap had a valid answer. The run stays inconclusive.

Use [matched pairs](CONTROLS.md) to investigate whether the cache caused a change.

**More:** [all fields, failed answers, the Python interface and limits](reference/STABILITY.md)
