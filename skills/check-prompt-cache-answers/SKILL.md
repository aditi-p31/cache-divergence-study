---
name: check-prompt-cache-answers
description: "Find out if prompt caching changes the answers of an LLM, with the CacheCheck command line tool. Use when the same prompt gives different answers at temperature 0; when an eval, test or agent run does not repeat; before a new version of vLLM, SGLang, llama.cpp or Ollama goes live; when the user asks if prefix caching, KV cache reuse or a provider's prompt cache is safe to leave on; or when cached token counts look wrong. Works with llama.cpp, vLLM, SGLang, Ollama, other OpenAI-compatible servers and hosted APIs. Not for making a cache faster, for semantic caches, or for HTTP caches."
license: MIT
compatibility: "Needs Python 3.8 or newer, a shell and a running model server. A hosted API needs the user's own key."
metadata:
  tool: llm-cachecheck
  homepage: https://github.com/aditi-p31/cache-divergence-study
---

# Check if prompt caching changes the answers

CacheCheck asks a model the same question with the cache in use and without it, and compares the two answers. Only the cache differs.

## 1. Look for the tool

```sh
llm-cachecheck --version
```

Version 0.15.0 or newer is right. If the command is missing or older, ask the user, then install it:

```sh
python3 -m pip install -U llm-cachecheck
```

`llm-cachecheck demo` shows a finished example. It needs no model.

## 2. Pick the command for the server

| The user runs | Run |
|---|---|
| llama.cpp, vLLM or SGLang | `llm-cachecheck check`. At another address: `llm-cachecheck check URL` |
| Ollama | `llm-cachecheck check --model TAG` |
| another local server | `llm-cachecheck local --runtime openai-compatible --base-url URL --model MODEL --preflight` |
| a hosted API | `llm-cachecheck hosted --provider openai --model MODEL --dry-run` |

`llm-cachecheck check --dry-run` only finds the server and prints the full command. It asks the model nothing. If there are several servers or models, it lists them. Ask the user which one.

For a base model or a server without a chat address, use `llm-cachecheck --base-url URL --completions`.

The server must report how many tokens came from its cache. Some need a start option for that:

- llama.cpp: `-np 1 --cache-ram 0`
- vLLM: `--enable-prompt-tokens-details`
- SGLang: `--enable-cache-report`
- Ollama: version 0.33.3 or newer

Do not restart a server of the user without asking.

**How many questions:** `--n 3` shows that the check works. It can miss a real difference: in some runs only 1 or 3 of 20 answers changed. For an answer you can rely on, leave `--n` out and run all 20.

**The user's own prompts:** add `--probes FILE`. The file has one conversation per line, a first question and a follow-up:

```json
{"id": "returns-1", "turn1": "A customer wants to return shoes bought 40 days ago. Write a reply.", "turn2": "Offer store credit instead."}
```

**A thinking model in Ollama:** add `--no-think`. **Answers that were cut:** only the text up to the cut is compared. `--max-tokens N` raises the limit.

**A hosted API costs money.** `--dry-run` prints the plan and sends nothing. Show the number of calls to the user. Only after a yes, run the same command with `--yes` in place of `--dry-run`. If the answers vary by themselves, add `--short-answers`.

## 3. Read the result

| Exit code | Meaning |
|---|---|
| 0 | no difference was found |
| 1 | at least one answer changed |
| 2 | no verdict. The output says why |

- Exit code 2 is not a pass. Say that there is no verdict, give the printed reason and what to change.
- Exit code 1 is a finding, not a crash.
- An answer that does not repeat by itself is not counted. The output says how many were valid.

## 4. Tell the user

1. The count as printed, for example "3 of 20 answers changed with the cache on", with the server and the model.
2. One example of a changed answer, if the user agrees to show answers.
3. What it means. A changed answer is not always a worse one. For runs that must repeat, such as evals and tests, turn prompt caching off:
   - llama.cpp: `--no-cache-prompt`
   - vLLM: `--no-enable-prefix-caching`
   - SGLang: `--disable-radix-cache`
   - Ollama: there is no single option that we know of. The check itself unloads the model to get an answer without the cache
4. What it does not mean. No difference in a few questions does not prove that there is none. A result holds for this model, this server version and these questions. To see if token scores moved although the text stayed the same, add `--logprobs` to `llm-cachecheck`.

**No difference, but the user's results still vary?** Then look for another cause, in this order:

1. Run the same job twice and compare the raw answers. If they are equal, the scoring varies and not the model.
2. Check that each request really has temperature 0 and a fixed seed.
3. Send one request at a time and in the same order. Requests that run together can change an answer.
4. Run the check again with `--probes` and the user's own prompts.

For a chat product, the speed of the cache is often worth more than exact repetition. Let the user decide.

## Ask first

- Before any call to a hosted API, and before you send prompts to a server that is not on this computer.
- Before a check of Ollama, or `llm-cachecheck local`, on a server that others use. It unloads and reloads the model many times. A full run with 20 questions can take minutes, or much longer with a large model.
- Before you change how a server is started.

Never print or save an API key. A report is written to the current folder, for example `cachecheck_local_report.json`. It holds the questions and answers. `--share-only` (first command) and `--no-text` (the other two) leave them out. Use them when a report will be shared.

## More questions, more commands

| Question | Read |
|---|---|
| Did the cache change new answers after an upgrade? | `llm-cachecheck compare before.json after.json` |
| Do the answers repeat, and is the cache the reason? | `llm-cachecheck repeat --help` |
| Does the agent still call its tools on a cache hit? | `llm-cachecheck repeat FILE.jsonl`, with `tools` in the request |
| Did a score of an Inspect AI run change? | `llm-cachecheck compare cache-on.eval cache-off.eval` |
| Did another eval score change, or only the wording? | `llm-cachecheck scores --help` |
| Are the cached token counts right? | `llm-cachecheck doctor --help` |
| Does an agent session replay the same after a restart? | `llm-cachecheck replay run-all --help` |

Guides: https://github.com/aditi-p31/cache-divergence-study/tree/main/cachecheck
