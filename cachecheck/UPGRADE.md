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
Without the cache, 5 of 20 answers are not the same as in the earlier report. The new setup changed them, not the cache.
The cache now changes answers that it did not change before.
```

This example shows the form only. It is not a measurement.

| Exit code | Meaning |
|---|---|
| 0 | No new difference |
| 1 | The cache changes an answer that it did not change before |
| 2 | No verdict. The screen says why |

## Use it as a gate

Keep one report as your list of known differences and give it to every run with `--baseline`. The job stays green while nothing new appears, also if your model always differs on a few prompts. When you accept a new difference, save the new report in its place.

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
