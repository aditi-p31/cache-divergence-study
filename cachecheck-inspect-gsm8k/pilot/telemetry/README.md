# Verify cache counts before SDK parsing

Each pass starts a fresh local vLLM server through Inspect. The wrapper observes the launch and the HTTP responses in that one process. It leaves the request body, response bytes and task scorer unchanged. Inspect's own logs still contain prompts and answers. Keep the entire run directory private.

## Run a pass

Use the pilot launcher with the pinned Python environment. The command form below shows where the launcher puts the normal Inspect arguments. The ellipsis stands for the complete frozen command, including every model argument.

```
python telemetry/capture.py --out A1/usage.jsonl --expected 100 -- eval inspect_evals/gsm8k …
```

Use a fresh, private directory per pass on a local filesystem with hard-link support. Keep loopback connections outside proxies and clear inherited server settings. The pilot preflight uses the same model and flags with two separate non-study questions and `--expected 2`. Stop if either preflight fails.

- **launch.json** contains the validated loopback host, the assigned port and a list of allowed flag names. No API key value is written. Inspect must omit the prefix flag in A and pass `--no-enable-prefix-caching` in B. An unexpected flag or a second launch invalidates the pass.
- **usage.jsonl** contains one row per generation in response order. The three fields are `id`, `prompt_tokens` and `cached_tokens`. Match each ID against Inspect's `output.response_id`. The total prompt count includes reused tokens. Inspect can split those across input and cache counters.
- **usage.jsonl.partial** retains incomplete observations on failure. A missing cache count appears as JSON null and stops the run. Keep partial files for troubleshooting and never promote them into completed passes. A successful pass requires a clean Inspect exit plus the exact count of distinct IDs.

The HTTP hooks permit model lookup and tokenization on the same managed endpoint. They reject streaming, SDK retries, unexpected endpoints, overlapping generations, repeated IDs, malformed counters and non-successful responses. They cannot detect another client's traffic, authenticate the server's counters or prove its internal configuration. Review the server's effective settings, request totals, clock and isolation separately.

## Why verify raw zeros

[Inspect's launch code](https://github.com/UKGovernmentBEIS/inspect_ai/blob/0faeb24835dff5859402a97dada507f39a7d198d/src/inspect_ai/_util/local_server.py#L443-L461) skips a Boolean false server argument. The wrapper observes the final flags and the [provider's own HTTP client](https://github.com/UKGovernmentBEIS/inspect_ai/blob/0faeb24835dff5859402a97dada507f39a7d198d/src/inspect_ai/model/_providers/openai_compatible.py#L185-L218). The [Inspect response mapping](https://github.com/UKGovernmentBEIS/inspect_ai/blob/0faeb24835dff5859402a97dada507f39a7d198d/src/inspect_ai/model/_openai.py#L1165-L1205) identifies the completion and separates cached tokens.

When local prefix lookup is disabled, [vLLM's cache manager](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/kv_cache_manager.py#L288-L293) returns zero. The pinned [chat server](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/entrypoints/openai/chat_completion/serving.py#L96-L114) can preserve an explicit zero with token details enabled. The pilot accepts only counts actually present in each response. No zero is inferred from a launch flag.

## Offline checks

From this directory run `python -B -m unittest -v test_capture.py`. The SDK case uses an in-memory transport and skips if the OpenAI and httpx2 packages are unavailable. Use the pinned environment for full coverage.
