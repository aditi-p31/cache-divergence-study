# Test conversations from your LiteLLM app

Log the calls your app makes through LiteLLM. Then replay them on a model server on your own computer, once warm and once freshly started, and see if the answers change.

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/aditi-p31/cache-divergence-study
cd cache-divergence-study && git sparse-checkout set cachecheck
pip install ./cachecheck
```

## 1. Log your calls

Add the callback to your app:

```python
import litellm
from llm_cachecheck.litellm_logger import RequestLog

litellm.callbacks = [RequestLog("calls.jsonl")]
```

Then make your calls with these settings:

```python
litellm.completion(
    model="hosted_vllm/YOUR-MODEL", api_base="http://127.0.0.1:8000/v1",
    messages=messages, temperature=0, max_tokens=256,
    litellm_session_id="support-1",      # the same id for the whole conversation
    max_retries=0, num_retries=0)
```

## 2. Convert the log

For a conversation of two calls:

```sh
llm-cachecheck-convert calls.jsonl --session support-1 --expected 2 --target 2 --out support-1.jsonl
```

`--expected` is the number of calls you made. `--target` is the call you want to test.

## 3. Replay it

The command prints your next command. Run it. It saves a plan, which you can now [replay on your server](REPLAY.md#2-run-it-four-times).

## Good to know

- **Want to try it first?** There is a [stored log](reference/CONVERT.md#try-it-on-the-stored-log) with made-up content.
- **Works with** the providers `openai` and `hosted_vllm`, without streaming.
- **Add answers to `messages` as plain dictionaries.** See the [full example](reference/CONVERT.md#log-your-own-calls).
- **Other logs do not work.** LiteLLM's standard payload and OpenTelemetry spans do not hold the request that was really sent.
- **Refused?** The output gives a reason. [What each reason means](reference/CONVERT.md#when-it-refuses)
- **Keep the log private.** It holds your prompts and answers.

[All options, reasons, tested versions and limits](reference/CONVERT.md)
