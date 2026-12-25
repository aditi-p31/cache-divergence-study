# The ranking changed. Did the winner?

A changed answer does not always matter. If your app uses only the first result, a swap in third place is harmless. This check tells you what changed: the whole order, the winner, the shortlist or the label.

## Try it

It uses recorded answers and needs no model:

```sh
pip install llm-cachecheck
llm-cachecheck study demo
```

The report is JSON on one long line. It compares two questions, each asked four times with the cache on and four times with it off:

| What | Changed |
|---|---|
| Whole order (`ranking`) | 3 of 8 |
| Top two (`top_k`) | 3 of 8 |
| Winner (`winner`) | **0 of 8** |

An app that shows only the winner would not notice. An app that shows two results would.

## Use your own results

First collect the answers with the [serial trial](examples/serial_trial/README.md#start-with-the-installed-commands). It gives you a plan and two files, one with the cache on and one with it off. If you only want to know what changed, leave out its `--answers` option. Then:

```sh
llm-cachecheck study check frozen.json enabled.jsonl disabled.jsonl --top-k 2
```

- **Are your answers labels, such as "accept"?** Leave out `--top-k 2`.
- **Did you give the trial an answer key?** Then it is needed here too: add `--answers answers.json --answers-sha256 HASH`. The report then also counts how many correct answers were lost and gained.
- **Have two servers or two sites?** `llm-cachecheck study compare` shows if the same questions changed on both.

| Exit code | Meaning |
|---|---|
| 0 | Nothing changed, and every scored answer is right. |
| 1 | An answer changed, or a stable answer is wrong. |
| 2 | Something is missing, so there is no result. |

Decide what matters to your app before you look at the result.

**More:** [all options, answer keys and comparing two sites](reference/STUDY.md)

## When both sites should reuse the same number of tokens

Add [`--require-matched-cache-counts`](reference/STUDY.md#require-the-same-measured-reuse-on-every-request) to `llm-cachecheck study compare` to check every probe and pass. This also checks prompt lengths and reported fingerprints. A missing or unequal required count makes the result inconclusive. Use this stricter check when replicating a setup with the same cache policy.
