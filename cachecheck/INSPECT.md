# Did the cache change your Inspect AI scores?

Run your [Inspect](https://inspect.aisi.org.uk/) task twice, once with the prompt cache and once without it. Then give CacheCheck both logs. It shows which samples got another grade, also when the total score stayed the same.

```sh
pip install -U llm-cachecheck      # where you run inspect eval, version 0.13.0 or later
```

**1. Run your task twice.** For example with vLLM:

```sh
inspect eval task.py --model vllm/MODEL --temperature 0 --max-connections 1 --log-dir cache-on \
    -M enable_prompt_tokens_details=true
inspect eval task.py --model vllm/MODEL --temperature 0 --max-connections 1 --log-dir cache-off \
    -M enable_prompt_tokens_details=true -M no_enable_prefix_caching=true
```

**2. Compare them:**

```sh
llm-cachecheck compare cache-on cache-off
```

```text
Scorer match
  with the cache     78 of 100 right
  without the cache  79 of 100 right
  grade changed      3   samples 3, 14, 45
                     1 better, 2 worse with the cache
```

These are the numbers of [our run](../cachecheck-inspect-gsm8k/README.md) of 100 GSM8K questions on vLLM 0.33.0. The totals differ by one, but three grades changed.

**3. Is it chance?** Run both once more and add the new logs. Only grades that change both times count:

```sh
llm-cachecheck compare cache-on cache-off --again cache-on-2 cache-off-2
```

| Exit code | Meaning |
|---|---|
| 0 | No grade changed |
| 1 | At least one grade changed |
| 2 | No result. The screen says why |

## More

| You want to | Do this |
|---|---|
| Use a llama.cpp server | turn the cache off with `--extra-body '{"cache_prompt": false}'` |
| Compare two server versions, or runs with other settings | add `--skip-hit-check` |
| Look at one scorer | add `--scorer NAME` |
| Use the result in a script | add `--json` |
| Verify an independent count or server ledger before replay | [strict sample import](reference/INSPECT_IMPORT.md) with `llm-cachecheck inspect import` |
| Restart the server in the middle of an agent run | [replay one sample](reference/INSPECT.md#replay-one-sample-after-a-restart) |

## Good to know

- **It checks the reported token counts.** One run must show reused tokens and the other none. `-M enable_prefix_caching=false` looks right, but [Inspect leaves it out](https://github.com/UKGovernmentBEIS/inspect_ai/issues/6483) and the cache stays on. CacheCheck then sees reused tokens in both runs and gives no result.
- **It prints no question and no answer,** only sample names, grades and counts. Your logs stay on your computer.
- **A changed grade is not always a worse one.** Look at the samples before you decide.

[How samples are matched, and all limits](reference/INSPECT.md)
