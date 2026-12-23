# Check a hosted model with your own key

See if the answer of a hosted model changes when the provider reads your prompt from its cache.

**Tried for real with OpenAI Chat Completions only** ([two runs](reference/HOSTED.md#real-runs)). The other providers were tested only with stand-in servers that follow their documentation.

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/aditi-p31/cache-divergence-study
cd cache-divergence-study && git sparse-checkout set cachecheck
pip install ./cachecheck
```

Then set your key and check one conversation:

```sh
export ANTHROPIC_API_KEY=...
llm-cachecheck-hosted --provider anthropic --model MODEL --n 1 --dry-run
llm-cachecheck-hosted --provider anthropic --model MODEL --n 1 --yes
```

Replace `MODEL` with a name from your provider. `--dry-run` prints the plan and sends nothing. The last line sends paid calls. [Commands for OpenAI, Azure, Bedrock, DeepSeek, Fireworks and Gemini](reference/HOSTED.md#first-run)

OpenAI's `gpt-6-luna` gave a clear result with short answers. The 30 calls cost less than one cent:

```sh
export OPENAI_API_KEY=...
llm-cachecheck-hosted --provider openai --model gpt-6-luna --short-answers --extra-body '{"reasoning_effort": "none"}' --yes
```

## What you see

From a [stand-in server that you can start yourself](reference/HOSTED.md#try-it-without-a-key-and-without-cost), without a key and without cost:

```
Same request, two answers (probe 1, near character 32):

  Cache miss  ...t is 4563 and the check is done....
  Cache hit   ...t is 4563 but one line needs a second lo...
...
1 of 1 valid probes gave a different answer on a cache hit.
...
outcome: divergence (exit 1)
```

The same request goes out twice past the cache and twice to read it. The provider's own token counts must show which is which. A difference counts only if a second test gives the same two answers again.

| Exit code | Meaning |
|---|---|
| 0 | No difference found |
| 1 | At least one answer changed |
| 2 | No verdict. The output says why |

## Good to know

- **It costs money.** `--n 1` sends 6 calls, or 11 if the answers differ. Retries come on top. Set a limit with `--max-calls`.
- **Your prompts and your key go only to the provider.** The key is never written to a file or the screen.
- **Your own conversations:** add `--probes FILE` ([format](reference/README.md#run-it-on-your-own-conversations)).
- **The report can hold short pieces of answers.** Add `--no-text` to leave them out.
- **Some providers get no verdict.** Gemini, for example, has no way to skip the cache. You then see counts and exit 2.
- **No verdict because the answers vary?** Add `--short-answers`. It asks for one word or number.
- **A difference can still be chance**, because many hosted models do not repeat their own answers. `--n 5 --repeats 3` makes that rarer, with 40 to 75 calls. It does not tell you which answer is better.

[All providers, options, costs and limits](reference/HOSTED.md) | [Run it in CI](CI.md)
