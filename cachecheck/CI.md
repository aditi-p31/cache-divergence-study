# Check the cache in CI

Stop a build when prompt caching changes an answer of your model.

Add this step to a job in GitHub Actions:

```yaml
      - id: cachecheck
        uses: aditi-p31/cache-divergence-study/cachecheck/action@cachecheck-v0.15.0
        with:
          mode: hosted
          provider: anthropic
          model: MODEL
          n: 5
          repeats: 3
          max-calls: 80
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

Replace `MODEL`. The runner needs `python3`. For a step that can never change, use the full hash of a commit in place of the tag.

**The step has not run on GitHub yet, and no real provider was called.** Its script was run on one computer with stand-in servers. You can do the same, without a key:

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/aditi-p31/cache-divergence-study
cd cache-divergence-study && git sparse-checkout set cachecheck
python3 cachecheck/examples/ci/run_action_locally.py --stand-in differs mode=hosted provider=anthropic model=made-up n=1
```

It ends with `the step exits 1`, because this stand-in changes its answer when the cache is used.

## What the result means

| Exit code | Meaning | The step |
|---|---|---|
| 0 | No difference found | passes |
| 1 | At least one answer changed, twice in the same way | fails |
| 2 | No verdict | passes with a warning |

To fail on exit 2 as well, add `fail-on: divergence-or-no-verdict`. The job summary has the result of each conversation.

## Good to know

- **Each run costs money.** The step above sends 40 calls, and up to 75 if answers differ. Once a week is a good start.
- **Your prompts go to the provider, but not into the log.** The action also keeps answers and your key out of the log and the reports.
- **No key, no cost:** `mode: offline` checks calls that you saved before. Use it for pull requests from forks, which get no secrets.
- **Your own server:** `mode: local` checks Ollama and other local servers on your own runner.
- **vLLM, SGLang or llama.cpp:** use [`llm-cachecheck --share-only`](reference/README.md#aggregate-reports-for-ci).
- **GitLab, Jenkins and other systems:** use [`gate.sh` or the GitLab job](reference/CI.md#gitlab-ci).

[All inputs, examples and limits](reference/CI.md) | [Example files](examples/ci/README.md)
