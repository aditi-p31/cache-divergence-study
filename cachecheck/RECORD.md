# Test your app's real conversations

Put the recorder between your app and its model server. It saves the conversation, so you can replay it on a warm server and on a freshly started one, and see if the answers change.

```
your app  ->  llm-cachecheck-record  ->  your model server
```

It records chat completion calls from an app in any language. Your app needs a new base URL and nothing else to install. For the replay you need a model server on your own computer that you can restart.

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/aditi-p31/cache-divergence-study
cd cache-divergence-study && git sparse-checkout set cachecheck
pip install ./cachecheck
```

## 1. Start the recorder

Give it the base URL that your app uses now:

```sh
llm-cachecheck-record --upstream http://127.0.0.1:8080/v1 --out recording
```

## 2. Run one conversation

Point your app at the recorder. With the OpenAI Python client:

```python
client = OpenAI(
    base_url="http://127.0.0.1:8900/v1",
    max_retries=0,
    default_headers={"Accept-Encoding": "identity"},
)
```

Use `temperature=0`, set a token limit and turn streaming off. Two turns are enough for a first try.

## 3. Press Ctrl-C

The recorder prints your next command:

```
Next: llm-cachecheck-replay import recording/trace-1.jsonl --expected 2 --target 2 --out recording/trace-1-plan.json
```

Run it. It saves a plan, which you can now [replay on your server](REPLAY.md#2-run-it-four-times).

## Good to know

- **No model at hand?** Try it with the [stand-in server](reference/RECORD.md#try-it-without-a-model).
- **Several conversations at once?** Name each one with the header `X-CacheCheck-Session`.
- **llama.cpp:** start the server with `--alias NAME` and use the same name in your requests.
- **No trace?** The output gives a reason. [What each reason means](reference/RECORD.md#which-calls-are-used)
- **Keep the folder private.** It holds your prompts and answers. API keys are never saved.

[All options, reasons, privacy details and limits](reference/RECORD.md)
