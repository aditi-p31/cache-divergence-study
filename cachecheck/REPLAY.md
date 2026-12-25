# Would your agent answer differently after a restart?

Replay a saved conversation twice on your own server: once with its cache, and once as if the server had restarted partway. CacheCheck compares the answers and shows the first one that changed.

```sh
pip install llm-cachecheck
llm-cachecheck replay demo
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
llm-cachecheck replay validate plan.json
```

<a id="2-run-it-four-times"></a>
## 2. Run it

Stop your server. Then give the command that starts it, with prompt caching on:

```sh
llm-cachecheck replay run-all plan.json --out-dir result \
    --base-url http://127.0.0.1:8080/v1 \
    --start "llama-server -m model.gguf --alias NAME --port 8080"
```

It starts a fresh server four times: twice for the whole conversation, and twice from the restart on. Running each one twice shows whether the answers repeat by themselves. Then it compares them:

```text
conversation 1 of 1: the answer to request 14 changed after the restart
```

Give several plans to replay several conversations. If your server cannot be started this way, [run the four steps yourself](reference/REPLAY.md#run-on-a-controlled-local-server).

## 3. Read the result

| Exit code | Status | Meaning |
|---|---|---|
| 0 | `agreement` | The answers matched |
| 1 | `difference` | An answer changed. `first_difference` is its number in the conversation |
| 2 | `inconclusive` | No verdict. `reason` says why |

## Good to know

- **It never runs a tool.** Tool results come from your recording and are sent as text.
- **It only talks to a server on your computer** (`127.0.0.1` or `[::1]`), without an API key.
- **The server must report cached tokens.** vLLM needs `--enable-prompt-tokens-details`, SGLang `--enable-cache-report`. If an older vLLM leaves out a count of zero, `run-all` reads the server's own counters.
- **Supported requests:** `temperature` 0, a token limit, text messages and function tools. [Full list](reference/REPLAY.md#prepare-a-private-plan)
- **A changed answer can be harmless.** The replay cannot tell whether your agent would still finish its task.
- **Keep the plan private.** It holds your prompts. The result files hold no text, only checksums and token counts. The server logs are your server's own output.

<a id="import-a-recorded-session-offline"></a>[All rules, reasons and limits](reference/REPLAY.md)

## Long sessions

Add [`--compact`](reference/REPLAY.md#replay-a-long-append-only-history) to `replay import` if a long, growing history repeats earlier messages. This requires the original answers to appear unchanged in later requests. If the agent rewrote its history, keep the ordinary plan.

If you can reproduce a difference, [trim the session](reference/REPLAY.md#reproduce-the-first-difference-with-fewer-requests) after the first changed answer. Then rerun the shorter plan on fresh servers and use `verify-trim` to check that it still shows the same change.
