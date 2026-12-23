# Does the cache change your score?

An answer can change its wording and still be right. This check looks at your grades. It tells you if the cache made an answer wrong that was right without it, and if that happens every time.

## Try it

```sh
llm-cachecheck-demo --score-gate
```

The example has two questions and two versions of a server. Both versions get one of two answers right with the cache, so the score looks the same. But the new version lost an answer that used to be right, and the check says so.

## Use your own questions

You need a llama.cpp server on your computer:

```sh
llama-server -m model.gguf -np 1 -c 4096 --cache-ram 0 --host 127.0.0.1 --port 8080
```

Put your questions in a file, one per line, like in the [example](examples/numeric.jsonl). The answers must be numbers. Then:

```sh
mkdir -p private
llm-cachecheck-collect examples/numeric.jsonl --expected 2 --worked --evidence private/paired.csv
llm-cachecheck-eval private/paired.csv --expected 2 --min-hit-percent 100
```

Each question is answered four times, twice with the cache and twice without.

| Exit code | Meaning |
|---|---|
| 0 | No grade changed. |
| 1 | At least one grade changed, both times. |
| 2 | The file or an option is wrong. |
| 3 | Not enough evidence. `reasons` says why. |

Do you use another server or another kind of question? [Write the four grades to a CSV file yourself](reference/EVALUATION.md#collect-comparable-observations).

## Compare scored builds in CI

Collect one file for the old version and one for the new. `llm-cachecheck-score-gate` then stops a release that lost a correct answer, even if the total stayed the same. It can also require a minimum score and write a JUnit report. [Here is the command](reference/EVALUATION.md#compare-scored-builds-in-ci).

**More:** [all options, fields and exit codes](reference/EVALUATION.md)
