# Check a vllm-rlt server

Does the prefix cache change the answers of your looped model? Start the model
twice, once with the cache and once without it, and let CacheCheck ask both the
same questions.

```bash
pip install -U llm-cachecheck
```

**1. Start two servers** with the options you normally use:

```bash
python -m vllm_rlt.entrypoints.serve --model MODEL --port 8000 --enable-prefix-caching
python -m vllm_rlt.entrypoints.serve --model MODEL --port 8100
```

For a CPU run, add `--device cpu --dtype float32 --attention-backend torch` to both.

**2. Compare them:**

```bash
llm-cachecheck --mode two-servers --completions --no-salt --skip-hit-check \
    --base-url http://127.0.0.1:8000 --nocache-url http://127.0.0.1:8100 \
    --model MODEL
```

You get one line per question, one changed answer side by side, and the count.
The exit code is 0 if nothing changed, 1 if an answer changed and 2 if there is
no verdict.

**Your own prompts:** add `--probes my_prompts.jsonl`, with one line per prompt:

```json
{"id": "p1", "turn1": "your long prompt", "turn2": " the text that follows the answer"}
```

## Good to know

- These steps follow the public vllm-rlt documentation of December 2026. They
  have not been run on a vllm-rlt server yet. If something does not fit,
  [open an issue](https://github.com/aditi-p31/cache-divergence-study/issues).
- vllm-rlt reports no cached tokens, so CacheCheck assumes the cache was used.
- It returns no log probabilities either, so only the text is compared. On
  servers that return them, [`--logprobs`](reference/README.md#same-text-different-scores)
  shows smaller changes too.
- Restart the caching server before each run.
