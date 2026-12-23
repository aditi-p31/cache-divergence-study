# CacheCheck

**Your prompt cache can change your model's answers. CacheCheck shows you if it does.**

Prompt caching makes LLM servers faster, and it is on by default in vLLM, SGLang and llama.cpp. You would expect the answers to stay the same. We asked the same questions with the cache on and off:

| Server | Model | Answers that changed |
|---|---|---|
| vLLM 0.33.0 | Qwen2.5-3B, 16-bit | **14 of 20** |
| SGLang 0.5.23 | Qwen2.5-3B, 16-bit | **12 of 20** |
| llama.cpp v0.9.0 | Qwen2.5-7B, 4-bit | **11 of 20** |

In each row only the cache changed: same model, same prompt, temperature 0. With the cache off, vLLM and SGLang repeated all 20 answers. ([Test setup](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#run-it))

## Try it in ten seconds

No server, no GPU, no API key:

```sh
pip install llm-cachecheck
llm-cachecheck-demo
```

It replays 20 saved conversations from a real model. Caching changed 3 of the answers.

You can also [explore it in your browser](https://huggingface.co/spaces/aditiPatodiya/cachecheck).

## Choose a workflow

In a build with the command menu, run `llm-cachecheck help`. Each command also
keeps its original name. For example, `llm-cachecheck demo` and `llm-cachecheck-demo`
replay the same saved answers. Use the hyphenated names with earlier releases.

| I want to | Start here |
|---|---|
| Check a server | Follow the setup below or use `llm-cachecheck local --help` |
| Analyze saved results | `llm-cachecheck scores --help` explains the paired CSV input |
| Replay a session | `llm-cachecheck replay --help` lists the restart checks |
| Compare two releases | `llm-cachecheck compare --help` shows the report inputs |

## Check your own server

```sh
llm-cachecheck --base-url http://127.0.0.1:8080
```

```
probe  9/20: same
probe 10/20: DIFFERENT (from character 578)
...
3 of 20 answers changed with the cache on.
```

| You run | Use |
|---|---|
| llama.cpp | the command above. Start the server with `-np 1 --cache-ram 0` |
| vLLM | add `--mode one-server --model MODEL`. [Two commands, step by step](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/VLLM.md) |
| SGLang | add `--mode one-server --model MODEL`. Start the server with `--enable-cache-report` |
| Ollama | [`llm-cachecheck-local --model TAG`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/LOCAL.md) |
| A base model, or a server with no chat address | add [`--completions`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#plain-completions) (version 0.10.0 or later) |
| Another local server, such as MLX LM | [`llm-cachecheck-local --runtime openai-compatible`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/LOCAL.md#other-local-servers). Tried so far only with `llama-server` |
| A hosted API, such as Anthropic or OpenAI | [`llm-cachecheck-hosted`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/HOSTED.md). Tried for real with OpenAI only |
| Your app's temperature, if it is not 0 | add [`--temperature 0.7`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#sampled-answers) (version 0.11.0 or later) |
| Your own prompts | add [`--probes my_conversations.jsonl`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#run-it-on-your-own-conversations) |
| Your app's real conversations | [record them](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/RECORD.md) or [convert LiteLLM logs](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/CONVERT.md) |

**Do you use Claude Code, Codex, Cursor or another coding agent?** [Install the skill](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/AGENT_SKILL.md) and just ask: "Does the cache change my answers?"

## What you can find out

- **Can I ship this upgrade?** [Compare before and after](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/UPGRADE.md) and stop the release only for a new difference (version 0.11.0 or later).
- **Did my eval score change, or only the wording?** [Check scored answers](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/EVALUATION.md).
- **Did a ranking, route or label change?** [Compare decisions](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/STUDY.md).
- **Can I trust the cache numbers my server reports?** [Run the doctor](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/DOCTOR.md).
- **Do my answers repeat, and is the cache the reason?** [Ask them several times](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/REPEAT.md) (version 0.11.0 or later).
- **Would my agent answer differently after a restart?** [Replay a saved session](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/REPLAY.md).

<a id="aggregate-reports-for-ci"></a>
**In CI:** exit code 0 means no difference was found, 1 means at least one answer changed, and 2 means the run could not tell. `--share-only` keeps prompts and answers out of the report. [CI guide](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#aggregate-reports-for-ci) · [Ready-made steps for hosted models and Ollama](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/CI.md)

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
  volume  = {14},
  pages   = {171967--171984},
  url     = {https://doi.org/10.1109/ACCESS.2026.3749922}
}
```

MIT License.
