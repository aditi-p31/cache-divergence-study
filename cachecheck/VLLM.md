# Check a vLLM server

Does prefix caching change the answers of your model? You need one GPU, one
server and two commands.

```bash
pip install -U llm-cachecheck
```

**1. Start vLLM** with your model. Give it no other traffic during the check:

```bash
vllm serve MODEL --port 8000 --generation-config vllm --enable-prompt-tokens-details
```

If memory is short, add `--max-model-len 4096`.

**2. Run the check:**

```bash
llm-cachecheck check
```

It holds 20 short conversations, 120 requests in all, one at a time. Each second
answer is made twice with the cache and twice without it. You see the count and
one changed answer side by side:

```text
14 of 20 answers changed with the cache on.
```

That is what we got with vLLM 0.33.0 and Qwen2.5-3B-Instruct (BF16) on an RTX 4090.

| Exit code | Meaning |
|---|---|
| 0 | No answer changed |
| 1 | At least one answer changed |
| 2 | No verdict. The screen says why |

## Go further

| You want to | Do this |
|---|---|
| Use your own prompts | add [`--probes my_conversations.jsonl`](reference/README.md#run-it-on-your-own-conversations) |
| Use the temperature of your app | add [`--temperature 0.7`](reference/README.md#sampled-answers) (version 0.11.0 or later) |
| See changes too small to reach the text | add [`--logprobs`](reference/README.md#same-text-different-scores) |
| Test vLLM's batch-invariant kernels | start the server with `VLLM_BATCH_INVARIANT=1` and run the check again |
| Replay a recorded agent run | [follow these steps](REPLAY.md) |
| Ask the same prompts several times | [see which answers move](REPEAT.md) (version 0.11.0 or later) |
| Compare two vLLM versions | [compare before and after](UPGRADE.md) (version 0.11.0 or later) |

## Good to know

- Prefix caching is on by default. If your setup turns it off, turn it on for
  this check.
- Turn thinking off for models that think before they answer.
- We ran this on vLLM 0.33.0. On another version, the tool stops with "no
  verdict" if the server ignores `cache_salt` or does not report cached tokens.
  For vLLM 0.11.0 [use this command](REPEAT.md).
- vLLM 0.34.0 and later cache in blocks of 64 tokens. With CacheCheck 0.18.0 or
  earlier, add `--hit-tolerance 64`. Without it, good cache hits can look too
  short. Later versions allow for this by themselves.

**Got a result? [Post it here](https://github.com/aditi-p31/cache-divergence-study/issues/new?template=cachecheck-result.yml).**
No change is just as useful to know. The result block on your screen holds no
prompts or answers.
