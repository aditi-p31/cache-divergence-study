# Check an upgrade before you ship it

You are about to change your server version, your model file or a flag. Does the cache now change answers that it did not change before? Compare a report from before with one from after.

```sh
pip install -U llm-cachecheck
```

**1. Before the upgrade,** save a report:

```sh
llm-cachecheck check --out before.json
```

`check` finds the server on your computer. For another one, give its address: `llm-cachecheck check http://HOST:PORT`.

**2. After it,** run the same check and name the earlier report:

```sh
llm-cachecheck check --out after.json --baseline before.json
```

The end of the output shows what is new:

```text
Compared with the earlier report, 20 conversations:
  new differences          2   (probes 7, 12)
  known differences        3   (probes 1, 4, 9)
  no longer different      1   (probe 3)
  no result now            0
Recompute path: 5 of 20 answers are not the same as in the earlier report.
First reply text: 18 unchanged, 2 changed, 0 unavailable across probes with two verdicts.
A changed first reply also changes the conversation sent for the follow-up.
Same first reply (18): follow-up text changed on the cache path for 2, on the recompute path for 3, on both for 1.
Also all replies stopped normally (15): follow-up text changed on the cache path for 1, on the recompute path for 2, on both for 1.
The latest report has differences outside the earlier list.
```

This example shows the form only. It is not a measurement.

| Exit code | Meaning |
|---|---|
| 0 | No new difference |
| 1 | At least one current difference was absent from the earlier list |
| 2 | No verdict. The screen says why |

## Did the same follow-up change?

The second question includes the first reply. If that reply changed, two runs can
send different conversations even when the probe file is identical. Check the
lines for matching first replies to see which path's follow-up text changed.
A change on both paths counts in both totals. A separate subset requires all
six recorded replies in **each** run to have finished with `stop`. This subset can be
small or absent. It describes the examples that finished, without estimating a
rate for the full workload. Matching visible text does not prove identical
tokens, templates or server settings.

`--json` adds `paired_text` with first-reply counts across probes with two verdicts.
The `same_first` and `same_first_all_stop` groups require visible reply text.
Each gives `pairs`, `cache_path_changed`, `recompute_path_changed`, `both_changed`,
and the gate counts `new`, `known`, `gone` for those pairs. These last three use
the recorded verdicts, which can include differences in reasoning. Reports with
hidden text still participate in the gate. A missing first reply counts as
unavailable. An explicitly inconclusive source keeps exit 2. If the rows can be compared,
`source_inconclusive` is true and their counts remain available.
The existing `answers_compared` and `answer_without_cache_moved`
cover all paired valid rows with visible recompute text, including changed histories.
Neither path name alone establishes actual cache use. Inspect the original
telemetry, especially if hit checks were skipped.

## Use it as a gate

Keep one report as your list of known differences and give it to every run with `--baseline`. The job stays green while nothing new appears, also if your model always differs on a few prompts. A difference with no earlier verdict also counts as new. The paired subsets do not change the gate. When you accept a new difference, save the new report in its place.

## More

| You want to | Do this |
|---|---|
| Use your own conversations | add [`--probes my_conversations.jsonl`](reference/README.md#run-it-on-your-own-conversations) to both runs |
| Compare two reports that you already have | `llm-cachecheck compare before.json after.json` |
| Check Ollama | save both reports with [`llm-cachecheck local`](LOCAL.md), then compare them |
| Test with several requests at once | [`llm-cachecheck repeat --at-once 8`](REPEAT.md) |
| Keep prompts and answers out of the files | [use `--share-only` with a private manifest](reference/README.md#compare-two-builds) |

## Good to know

- **Use the same settings for both runs.** The command refuses two runs with other prompts, seeds or token limits.
- **It compares by conversation.** If one difference goes away and another appears, the count stays the same, but you still see it.
- **A full report holds your prompts' answers.** The comparison shows only counts and probe numbers. `--json` prints them for a script.
- **A changed answer is not always a worse one.** To see if your scores moved, [check scored answers](EVALUATION.md).
