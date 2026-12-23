# Test your app's real conversations

Put the recorder between your app and its model server. It saves the conversation, so you can replay it with and without the prompt cache.

```
your app  ->  llm-cachecheck-record  ->  your model server
```

It works with any language and any OpenAI-compatible server. Your app needs a new base URL and nothing else to install.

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
Next: llm-cachecheck-replay import recording/trace-1.jsonl --expected 3 --target 2
```

Run it, then follow the [replay guide](REPLAY.md) to compare the answers.

## Good to know

- **No model at hand?** Try it with the [stand-in server](reference/RECORD.md#try-it-without-a-model).
- **Several conversations at once?** Name each one with the header `X-CacheCheck-Session`.
- **llama.cpp:** start the server with `--alias NAME` and use the same name in your requests.
- **No trace?** The output gives a reason. [What each reason means](reference/RECORD.md#which-calls-are-used)
- **Keep the folder private.** It holds your prompts and answers. API keys are never saved.

[All options, reasons, privacy details and limits](reference/RECORD.md)
