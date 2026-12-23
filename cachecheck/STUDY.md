# The ranking changed. Did the winner?

A changed answer does not always matter. If your app uses only the first result, a swap in third place is harmless. This check tells you what changed: the whole order, the winner, the shortlist or the label.

## Try it

It uses recorded answers and needs no model:

```sh
llm-cachecheck-study demo
```

The demo compares answers with the cache on and off, for two questions over four passes:

| What | Changed |
|---|---|
| Whole order (`ranking`) | 3 of 8 |
| Top two (`top_k`) | 3 of 8 |
| Winner (`winner`) | **0 of 8** |

An app that shows only the winner would not notice. An app that shows two results would.

## Use your own results

First collect the answers with the [serial trial](examples/serial_trial/README.md). It gives you a plan and two files, one with the cache on and one with it off. Then:

```sh
llm-cachecheck-study check frozen.json enabled.jsonl disabled.jsonl --top-k 2
```

- **Know the right answers?** Add `--answers answers.json` and its SHA-256 with `--answers-sha256`. The report then also counts which correct answers were lost and gained.
- **Have two servers or two sites?** `llm-cachecheck-study compare` shows if the same questions changed on both.

| Exit code | Meaning |
|---|---|
| 0 | Nothing changed, and every scored answer is right. |
| 1 | An answer changed, or a stable answer is wrong. |
| 2 | Something is missing, so there is no result. |

Decide what matters to your app before you look at the result.

**More:** [all options, answer keys and comparing two sites](reference/STUDY.md)
