# CacheCheck

**Your prompt cache can change your model's answers. CacheCheck shows you if it does.**

Prompt caching makes LLM servers faster, and it is on by default in vLLM, SGLang and llama.cpp. You would expect the answers to stay the same. We asked the same questions with the cache on and off:

| Server | Model | Answers that changed |
|---|---|---|
| vLLM 0.33.0 | Qwen2.5-3B, 16-bit | **14 of 20** |
| SGLang 0.5.23 | Qwen2.5-3B, 16-bit | **12 of 20** |
| llama.cpp v0.9.0 | Qwen2.5-7B, 4-bit | **11 of 20** |

We switched caching on and off with the same model, prompt and temperature 0. A cache hit can also change how the server batches the remaining tokens. With the cache off, vLLM and SGLang repeated all 20 answers. ([Test setup](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#run-it))

## Start here

```sh
pip install llm-cachecheck

llm-cachecheck demo      # see it work: no server, no GPU, no key
llm-cachecheck check     # test the model server on your computer
```

`check` finds your llama.cpp, vLLM, SGLang or Ollama server by itself, picks the right test and shows you an answer that changed:

```text
Found llama.cpp b10434 at http://127.0.0.1:8080.
...
Same conversation, same settings, two answers (probe 3):

  Request    Now describe one situation where a hash table lookup becomes slow.
  Cache off  ... leading to a high number of probes or lookups needed to find the correct value ...
  Cache on   ... leading to a high number of probes or a large number of entries in the linked list ...
```

Another address? `llm-cachecheck check http://HOST:PORT`. No server yet? `check` tells you how to start one.

You can also [explore it in your browser](https://huggingface.co/spaces/aditiPatodiya/cachecheck).

## The four commands

| Command | What it answers |
|---|---|
| `llm-cachecheck demo` | What does a changed answer look like? |
| `llm-cachecheck check` | Does the cache change the answers of **my server**? |
| `llm-cachecheck compare A B` | What changed between **two runs**? Give it two reports, for example [before and after an upgrade](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/UPGRADE.md), or two [Inspect AI](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/INSPECT.md) logs |
| `llm-cachecheck replay` | Would **my agent** answer differently [after a restart](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/REPLAY.md)? |

That is all you need for most work. In CI, exit code 0 means no difference, 1 means something changed and 2 means no result. ([Ready-made steps](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/CI.md))

<a id="aggregate-reports-for-ci"></a>
## When you need more

| You want to | Guide |
|---|---|
| Use your own prompts | add [`--probes FILE`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#run-it-on-your-own-conversations), [record your app](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/RECORD.md) or [convert LiteLLM logs](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/CONVERT.md) |
| See if your **scores** changed, not only the words | [Inspect AI runs](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/INSPECT.md) or [your own questions](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/EVALUATION.md) |
| Test a paid API, such as OpenAI or Anthropic | [see the number of calls first, then run](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/HOSTED.md). Tried for real with OpenAI only |
| Check if your agent still **calls its tools** on a cache hit | [repeat with tools](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/REPEAT.md#does-the-cache-change-a-tool-call) |
| Ask many times, or many at once | [repeat](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/REPEAT.md) |
| Check whether requests shared a batch | [Compare scheduler records](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/CONCURRENCY.md) with `llm-cachecheck concurrency` |
| Verify a single Inspect AI sample against server records | [Check the calls before replay](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/INSPECT_IMPORT.md) |
| Check a ranking, a route or a label | [decisions](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/STUDY.md) |
| Find out if the cache numbers are right | [doctor](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/DOCTOR.md) |
| Test at the temperature of your app, a base model, or token scores | [`--temperature`, `--completions`, `--logprobs`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md) |
| Keep prompts and answers out of the report | [`--share-only`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/README.md#aggregate-reports-for-ci) |
| Set up vLLM or Ollama step by step | [vLLM](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/VLLM.md) · [Ollama](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/LOCAL.md) · [other local servers](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/LOCAL.md#other-local-servers), tried so far only with `llama-server` |
| Let Claude Code, Codex or Cursor do it | [install the skill](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/AGENT_SKILL.md) and ask: "Does the cache change my answers?" |

`llm-cachecheck help` lists every command. See the [release notes](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/CHANGELOG.md) for stricter checks on retries and missing evidence.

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
