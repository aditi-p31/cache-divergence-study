# Did prompt caching change any grades in your Inspect AI evaluation?

Which grades changed even if the overall score stayed the same? CacheCheck compares the same samples across [Inspect AI](https://inspect.aisi.org.uk/) logs, shows which grades changed and checks whether the logs recorded cache reuse.

## Try it without a model

[Download the sample logs](examples/inspect-routing.zip?raw=true), unzip them and open a terminal in the folder with `on.json`. Use your Inspect environment or a fresh Python virtual environment. These are simulated support requests. No GPU, API key or customer data is needed.

```sh
python3 -m pip install inspect-ai 'llm-cachecheck>=0.17.1'
llm-cachecheck compare on.json off.json
```

Both runs route **4 of 5** requests correctly. With caching, the refund request goes to the wrong team. Without caching, the address change goes to the wrong team. The command returns **1** because two grades changed. That's the expected result.

## Check your own logs

Install `llm-cachecheck` in the environment where you run Inspect. If you already have two logs, go to step 2.

**1. Run your task twice.** For example with vLLM:

```sh
inspect eval task.py --model vllm/MODEL --temperature 0 --max-connections 1 --log-dir cache-on \
    -M enable_prompt_tokens_details=true
inspect eval task.py --model vllm/MODEL --temperature 0 --max-connections 1 --log-dir cache-off \
    -M enable_prompt_tokens_details=true -M no_enable_prefix_caching=true
```

**2. Compare the logs.**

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

This output comes from [a separate run of 100 GSM8K questions](../cachecheck-inspect-gsm8k/README.md) on vLLM 0.33.0. The totals differ by one, but three grades changed.

**3. Did it happen again?** Run both settings once more, saving each log in a new folder. Compare all four logs to see which grade changes repeated.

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

- **It checks the reported token counts.** One run must show reused tokens and the other none. In [our vLLM test](https://github.com/UKGovernmentBEIS/inspect_ai/issues/6483#issuecomment-7851249036), Inspect omitted the flag for `-M enable_prefix_caching=false` and caching stayed on. CacheCheck then sees reused tokens in both runs and gives no result.
- **The comparison runs locally.** It omits question and answer text. Check sample IDs, filenames and settings before sharing output.
- **A changed grade is not always a worse one.** Look at the samples before you decide.

[How samples are matched, and all limits](reference/INSPECT.md)
