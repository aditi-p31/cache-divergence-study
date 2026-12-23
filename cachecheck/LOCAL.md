# Check Ollama on your computer

See if prompt caching changes the answers of a model you run in Ollama.

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/aditi-p31/cache-divergence-study
cd cache-divergence-study && git sparse-checkout set cachecheck
pip install ./cachecheck
```

Then pick a model and check it:

```sh
ollama list
llm-cachecheck-local --model TAG --n 3
```

Replace `TAG` with a name from `ollama list`. `--n 3` is a quick first try. Leave it out to run all 20 conversations. You need Ollama 0.33.3 or newer.

## What you see

From a real run with a small Qwen model:

```
probe  8/20: same
probe  9/20: DIFFERENT (from character 42)
probe 10/20: same
...
1 of 19 answers differed with the cache in use.
verdict: divergence (exit 1)
```

Each conversation runs with the model still loaded, so its cache is used, and again right after unloading it. `DIFFERENT` means that the two answers did not match.

| Exit code | Meaning |
|---|---|
| 0 | No difference found |
| 1 | At least one answer changed |
| 2 | No verdict. The output says why |

## Good to know

- **It reloads the model many times**, about 80 for a full run. That took 4 minutes with a 0.5B model. Do not run it on a server that others are using.
- **It only talks to your Ollama** and never downloads a model.
- **Thinking models:** add `--no-think`.
- **Another local server:** use `--runtime openai-compatible` ([servers and commands](reference/LOCAL.md#other-local-servers)).
- **Your own conversations:** add `--probes FILE` ([format](reference/README.md#run-it-on-your-own-conversations)).
- **The report holds every answer.** It is saved as `cachecheck_local_report.json`. Keep it private if your prompts are.
- **A difference does not tell you which answer is better**, and a freshly started model can play a part in it.

[All options, verdicts, tested versions and limits](reference/LOCAL.md)
