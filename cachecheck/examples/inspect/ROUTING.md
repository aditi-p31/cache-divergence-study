# Which customer got the wrong answer?

Both runs send four of five requests to the right team. Check which request went to the wrong team in each run before you rely on the total.

All examples are fictional. The tickets, answers and cache counters are simulated. These files exercise the comparison and do not measure a model or establish what caused a difference. The ZIP contains only this guide and Inspect JSON files.

## Run your first comparison

Open a terminal in the folder with `on.json`. In a Python environment with Inspect AI and CacheCheck installed, the examples run offline. To install the packages first, you will need an internet connection.

```sh
python3 -m pip install inspect-ai 'llm-cachecheck>=0.17.1'
llm-cachecheck compare on.json off.json
```

**Both runs get 4 of 5 right.** The command returns exit code 1 because the grades changed for `address` and `refund`. This is the expected result.

| Request | Expected team | With cache | Without cache |
|---|---|---|---|
| Redirect a parcel | Shipping | Shipping | Account |
| Charged twice | Billing | Account | Billing |

The other three requests kept their correct routes. In the simulated run with caching, four requests report reuse. All five report explicit zeros in the run without caching.

## Check the result twice

```sh
llm-cachecheck compare on.json off.json --again on-repeat.json off-repeat.json
```

Both differences should appear again. On real tasks, repeat each setup because answers can also change with the same settings.

## Check a clean comparison and missing data

Run each command separately.

| Command | Expected result | Exit code |
|---|---|---|
| `llm-cachecheck compare steady.json off.json` | No grade changed. Both runs still get one case wrong. | 0 |
| `llm-cachecheck compare on.json unknown.json` | No result. The second log has no cache counts. | 2 |

The log `unknown.json` has no cache counters, so reuse is unknown. In `off.json` every request reports an explicit zero.

## Try your own task

Use one log with measured reuse and another with explicit zeros. Keep the task, samples, model, scoring and settings fixed apart from caching. Compare the logs locally. You can use your existing files without uploading them.

```sh
llm-cachecheck compare cache-on.eval cache-off.eval
```

For each change, check which answer was right and whether it would change an action. Inspect logs can contain private information. Review any report before sharing it, including sample IDs.

[Guide for your own evaluation](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/INSPECT.md) · [Results from 100 real math questions](https://github.com/aditi-p31/cache-divergence-study/tree/main/cachecheck-inspect-gsm8k)

Use CacheCheck 0.17.1 or later. The examples use the Inspect AI 0.3.298 log format.
