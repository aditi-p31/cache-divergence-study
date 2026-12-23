# Does the cache change your score?

An answer can change its wording and still be right. This check looks at your grades. It tells you if the cache made an answer wrong that was right without it, and if that happens every time.

## Try it

```sh
pip install llm-cachecheck
llm-cachecheck-demo --score-gate
```

The example compares an old and a new version of a server. With the cache, both get 1 of 2 answers right, so nothing looks wrong. But the new version lost an answer that the old one had right. Look for `"warm_losses": 1`. Warm means with the cache.

## Use your own questions

You need a llama.cpp server on your computer:

```sh
llama-server -m model.gguf -np 1 -c 4096 --cache-ram 0 --host 127.0.0.1 --port 8080
```

Put your questions in `questions.jsonl`, one per line, like in the [example](examples/numeric.jsonl). Each answer is a number in quotes, such as `"22"`. Then, with the number of your questions after `--expected`:

```sh
mkdir -p private
llm-cachecheck-collect questions.jsonl --expected 2 --worked --evidence private/paired.csv
```

Each question is answered four times, twice with the cache and twice without. The report is printed at the end.

| Exit code | Meaning |
|---|---|
| 0 | No grade changed. |
| 1 | At least one grade changed, both times. |
| 2 | The file, an option or the server setup is wrong. |
| 3 | Not enough evidence. `reasons` says why. |

Do you use another server or another kind of question? [Write the four grades to a CSV file yourself](reference/EVALUATION.md#collect-comparable-observations).

## Compare scored builds in CI

Collect one file for the old version and one for the new. `llm-cachecheck-score-gate` then stops a release that lost a correct answer, even if the total stayed the same. It can also require a minimum score and write a JUnit report. [Here is the command](reference/EVALUATION.md#compare-scored-builds-in-ci).

**More:** [all options, fields and exit codes](reference/EVALUATION.md)
