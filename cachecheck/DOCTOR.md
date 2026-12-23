# Can you trust your server's cache numbers?

CacheCheck needs to know, for each reply, how many prompt tokens came from the cache. Some servers leave that number out, or leave it out only when it is zero. The doctor finds out before you spend an hour on a test.

## Try it

This runs offline, on three invented replies:

```sh
pip install llm-cachecheck
llm-cachecheck-doctor demo
```

Look for `"cached_tokens": [0, 16, 0]` and `preflight_passed`. That is the pattern of a healthy server: nothing from the cache at first, something on the repeat, nothing with the cache off.

## Check your server

1. Save one long chat request as `request.json`, with `"temperature": 0` and a `"max_tokens"` value, and without streaming. Use a server that nobody else is using.
2. Start the server with the cache on. Send the request twice. Save the replies as `first.json` and `repeat.json`.
3. Start it again with the cache off. Send the request once more and save it as `off.json`.

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' -d @request.json > first.json
```

4. Check the three replies:

```sh
llm-cachecheck-doctor preflight request.json first.json repeat.json off.json
```

`preflight_passed` means you can go on. Now restart the servers before the real test.

## If it does not pass

| It says | Try this |
|---|---|
| `missing_cache_count` | The server does not report the number. For vLLM add `--enable-prompt-tokens-details`, for SGLang `--enable-cache-report`. |
| `first_not_cold` | The server had seen this request before. Restart it. |
| `off_hit` | The cache was not off, or the reply came from another server. |
| `invalid_request` | The request has no `"temperature": 0`, no token limit, or it asks for streaming. |
| `repeat_missed` | Make the prompt longer. Very short prompts are not cached. |

vLLM 0.11.0 can leave out a zero even with the flag. [Here is what to do](examples/serial_trial/VLLM_011.md).

**More:** [every message, and how to use your engine's own logs instead](reference/DOCTOR.md)
