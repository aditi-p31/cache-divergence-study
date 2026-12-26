# Can we check a warm and cold response privately?

This optional example checks one condition before a larger evaluation. Can the service report positive cached tokens on a known warm read and a measured zero on its cold control? The owner of the service verifies the two conditions separately. Both example files here are invented.

## Run the example

Review check_pair.py first. In a fresh directory with Python 3.8 or newer on a POSIX machine, install [llm-cachecheck 0.15.0 from PyPI](https://pypi.org/project/llm-cachecheck/0.15.0/). Use your usual approved package source. The helper depends on the recorded-chat reader from this specific version. It is a separate example and is not part of that release.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install llm-cachecheck==0.15.0
python -IB check_pair.py warm.json cold.json
~~~

Expect exit 0 and `warm_positive_cold_zero`. Reverse the two example filenames and expect exit 3. Only installation needs a package source. The helper runs locally, makes no model requests and reports only a status. Use non-sensitive filenames since shells and job histories can retain arguments.

## Try two existing replies

1. Select two completed, non-streaming, plain-text chat responses with unique IDs and the same model label and prompt token count. Verify the same request, scorer settings, backend and execution conditions separately. Use a supported cache control and server evidence to identify the warm read and cold control. Latency alone is insufficient.
2. Keep the data in a private directory. Use each original service JSON body in its own UTF-8 file, as received before any SDK defaults. Omit transport headers. Keep all response fields intact. The limit is 8 MiB per file and per wrapped record. No JSONL conversion, prompts, credentials or uploads are required.
3. Run the last command above using your two private paths in warm, cold order. The helper reads `usage.prompt_tokens_details.cached_tokens` or `timings.cache_n` and requires a positive `usage.prompt_tokens`. Never replace a missing measurement with zero.

| Exit | What to do |
|---|---|
| 0 | Check the actual cache path and isolation with server records. A reported pattern alone cannot establish correct execution, equivalent answers or the cause of a difference. |
| 2 | Check installation, file format, response completion, IDs and counter consistency. The command accepts the two raw chat replies only. The CacheCheck CLI supports additional formats. |
| 3 | Stop here. Check model, token count, missing telemetry, reversed files or controls. Reported system fingerprints must match if supplied. Never reorder the evidence to force a pass. |

If the check is useful, try `llm-cachecheck-chat demo` for a synthetic comparison across two releases. The [saved-response guide](https://github.com/aditi-p31/cache-divergence-study/tree/32c878a68f2a4db417539729eba07fb2d9637845/cachecheck/examples/recorded_chat) describes the separate file format, request constraints, grades and repetitions needed for a real comparison. Keep data in-house. No result or endorsement is required.
