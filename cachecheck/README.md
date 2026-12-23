# CacheCheck

**Your prompt cache can change your model's answers. CacheCheck shows you if it does.**

Prompt caching makes LLM servers faster, and it is on by default in vLLM, SGLang and llama.cpp. You would expect the answers to stay the same. We asked the same questions with the cache on and off:

| Server | Answers that changed |
|---|---|
| vLLM 0.33.0 | **14 of 20** |
| SGLang 0.5.23 | **12 of 20** |
| llama.cpp v0.9.0 | **11 of 20** |

Same model, same prompt, temperature 0. With the cache off, vLLM and SGLang repeated all 20 answers. ([Test setup](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#run-it))

## Try it in ten seconds

No server, no GPU, no API key:

```sh
pip install llm-cachecheck
llm-cachecheck-demo
```

It replays 20 saved conversations with a real model. Caching changed 3 of the answers.

You can also [explore it in your browser](https://huggingface.co/spaces/aditiPatodiya/cachecheck).

## Check your own server

```sh
llm-cachecheck --base-url http://127.0.0.1:8080
```

```
probe  9/20: same
probe 10/20: DIFFERENT (from character 578)
...
3 of 20 valid probes gave a different turn-2 answer on the cache path.
```

| You run | Use |
|---|---|
| llama.cpp | the command above. Start the server with `-np 1 --cache-ram 0` |
| vLLM or SGLang | add `--mode one-server --model MODEL` ([server flags](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#run-it)) |
| Ollama | [`llm-cachecheck-local --model TAG`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/LOCAL.md) (new) |
| Your own prompts | add [`--probes my_conversations.jsonl`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#run-it-on-your-own-conversations) |
| Your app's real conversations | [record them](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/RECORD.md) or [convert LiteLLM logs](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/CONVERT.md) (new) |

The commands marked new are not on PyPI yet. Get them from this repository (about 2 MB):

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/aditi-p31/cache-divergence-study
cd cache-divergence-study && git sparse-checkout set cachecheck
pip install ./cachecheck
```

## What you can find out

- **Can I ship this upgrade?** [Compare two builds](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#compare-two-builds) and stop the release if a new difference appears.
- **Did my eval score change, or only the wording?** [Check scored answers](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/EVALUATION.md).
- **Did a ranking, route or label change?** [Compare decisions](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/STUDY.md).
- **Can I trust the cache numbers my server reports?** [Run the doctor](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/DOCTOR.md).
- **Would my agent answer differently after a restart?** [Replay a saved session](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/REPLAY.md).

<a id="aggregate-reports-for-ci"></a>
**In CI:** exit code 0 means no answer changed, 1 means at least one did, and 2 means the run could not tell. `--share-only` keeps prompts and answers out of the report. [CI guide](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#aggregate-reports-for-ci)

## Found a difference?

For runs that must repeat, turn prompt caching off: `--no-cache-prompt` in llama.cpp, `--no-enable-prefix-caching` in vLLM, `--disable-radix-cache` in SGLang. A changed answer is not always a worse one, so check what it does to your task first.

Then [tell us what you saw](https://github.com/aditi-p31/cache-divergence-study/issues/new?template=cachecheck-result.yml). Every result helps.

## Why you can trust the result

- Every answer is requested twice. If it does not repeat by itself, it does not count.
- By default, the server's own token counts must show that the cache was really used. If they do not, the run does not pass.
- Your prompts go to the server you name. There is no account and no telemetry.
- It is plain Python 3.8+ with no other packages.

<a id="compare-two-builds"></a><a id="try-the-comparison-offline"></a>
**More:** [all options and limits](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md) · [changes](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/CHANGELOG.md) · [the study behind it](https://github.com/aditi-p31/cache-divergence-study)

## Cite

CacheCheck comes from a peer-reviewed study in IEEE Access:

```bibtex
@article{patodiya2026samerequest,
  title   = {Same Request, Different Answer: Quantization Amplifies
             Cache-Induced Divergence in LLM Serving},
  author  = {Patodiya, Aditi},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3749922},
  note    = {Early Access},
  url     = {https://doi.org/10.1109/ACCESS.2026.3749922}
}
```

MIT License.
