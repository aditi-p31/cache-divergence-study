# Would your agent answer differently after a restart?

Replay a saved conversation twice on your own server: once with its cache, and once as if the server had restarted partway. CacheCheck compares the answers and shows the first one that changed.

```sh
pip install llm-cachecheck
llm-cachecheck-replay demo
```

The demo needs no server. For your own conversation you need a plan file and a model server on your computer.

## 1. Get a plan

| You have | Do this |
|---|---|
| An app you can run | [record a conversation](RECORD.md) |
| An app that uses LiteLLM | [convert its log](CONVERT.md) |
| Your own saved requests and answers | [import them](reference/REPLAY.md#import-a-recorded-session-offline) |

Then check it. Nothing is sent yet:

```sh
llm-cachecheck-replay validate plan.json
```

## 2. Run it four times

**Start your server fresh before each line,** with prompt caching on and no other traffic.

```sh
URL=http://127.0.0.1:8080/v1
llm-cachecheck-replay run plan.json --arm warm --base-url "$URL" --out w1.json
llm-cachecheck-replay run plan.json --arm cold --base-url "$URL" --out c1.json
llm-cachecheck-replay run plan.json --arm cold --base-url "$URL" --out c2.json
llm-cachecheck-replay run plan.json --arm warm --base-url "$URL" --out w2.json
```

`warm` sends the whole conversation. `cold` starts at the request after the restart. Each one runs twice, to show that the answers repeat by themselves.

## 3. Compare

```sh
llm-cachecheck-replay compare plan.json w1.json c1.json c2.json w2.json
```

| Exit code | Status | Meaning |
|---|---|---|
| 0 | `agreement` | The answers matched |
| 1 | `difference` | An answer changed. `first_difference` is its number in the conversation |
| 2 | `inconclusive` | No verdict. `reason` says why |

## Good to know

- **It never runs a tool.** Tool results come from your recording and are sent as text.
- **It only talks to a server on your computer** (`127.0.0.1` or `[::1]`), without an API key.
- **The server must report cached tokens.** vLLM needs `--enable-prompt-tokens-details`, SGLang `--enable-cache-report`.
- **Supported requests:** `temperature` 0, a token limit, text messages and function tools. [Full list](reference/REPLAY.md#prepare-a-private-plan)
- **A changed answer can be harmless.** The replay cannot tell whether your agent would still finish its task.
- **Keep the plan private.** It holds your prompts. The result files hold no text, only checksums and token counts.

<a id="import-a-recorded-session-offline"></a>[All rules, reasons and limits](reference/REPLAY.md)
