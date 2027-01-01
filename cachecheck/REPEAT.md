# Do your answers repeat, and is the cache the reason?

You asked the same prompts several times, at temperature 0, and a few answers changed. This command asks them again, once with prompt caching on and once with it off, and shows which answers move.

It starts and stops your server by itself, so each run begins with an empty cache.

```bash
pip install -U llm-cachecheck
```

**1. Put your prompts in a file,** one per line. `group` is optional. Use it to compare the prompts that changed with a few that did not:

```json
{"id": "p1", "group": "changed", "prompt": "Rank these three answers. ..."}
{"id": "p2", "group": "control", "prompt": "Rank these three answers. ..."}
```

**2. Run it.** Give the command that starts your server, and the flag that turns its cache off:

```bash
llm-cachecheck repeat prompts.jsonl --model MODEL --passes 5 \
    --base-url http://127.0.0.1:8000 \
    --start "vllm serve MODEL --port 8000 --generation-config vllm" \
    --cache-off="--no-enable-prefix-caching"
```

You see every prompt, and a summary like this:

```text
Cache on: 6 prompts, 5 passes
  p1 pass 1 differs, the later ones agree   cached tokens 0, then 912
  ...
3 of 6 prompts changed their answer between passes with the cache on, 3 of them only on pass 1.
0 of 6 prompts changed their answer between passes with the cache off.
```

This example shows the form only. It is not a measurement.

| Exit code | Meaning |
|---|---|
| 0 | Every answer repeated, and the cache changed none |
| 1 | An answer changed, or an expected answer or tool call was missing or wrong |
| 2 | No verdict. The screen says why |

## Change it to fit

| You want to | Do this |
|---|---|
| Compare only a ranking, label or score | `--answer "Ranking: (.*)"` |
| Check that the answer is also right | put `expect_answer` beside the prompt. [See below](#check-that-the-answer-is-right) |
| Check the first reply and later hits against every uncached reply | Add `--show-controls` to a run with `--cache-off` |
| Turn thinking off | `--no-thinking` |
| Send your exact request | use `"request": {...}` in place of `"prompt"` |
| Send it with nothing added, not even a seed | Add `--as-is` |
| Check if your agent still calls its tools | put `tools` in that request. [See below](#does-the-cache-change-a-tool-call) |
| Test under load | `--at-once 8` |
| Use SGLang | `--cache-off="--disable-radix-cache"`, and start it with `--enable-cache-report` |
| Use llama.cpp | `--in-a-row --cache-off="--no-cache-prompt"` |
| Use TensorRT-LLM | `--in-a-row --cache-off="--set kv_cache_config.enable_block_reuse=false"`. [Example and result](examples/tensorrt-llm/README.md) |
| Use oMLX on a Mac | `--in-a-row --cache-off="--no-cache"`, with an empty cache folder. [Example with 12 prompts](examples/omlx/README.md) |
| Use a server that already runs | leave out `--start` and `--cache-off` |
| Repeat a plain prompt without a chat template | Add `--completions` |
| Isolate prompts that share a prefix | Add `--restart-per-prompt` to a command with `--start` |

Full requests can override the command defaults. The summary reports the temperature, seed and token
limit sent to the server, including limits supplied as `max_completion_tokens`. The server may ignore them.
If limits differ across prompts, the summary says “varies by request”. If a row supplies both limit
fields, the summary leaves the limit unresolved. Model names that differ from `--model` stay in the
input file. In these cases the corresponding JSON value is `null` and `request_setting_notes`
explains why. Keep the original prompt file to reproduce the settings.

To test a running server, omit `--start`. To test a single setting, omit `--cache-off`.
Explicit empty or whitespace-only values for either option stop the command before it
sends a request. This helps catch an unset variable in an automated run.

## Does the cache change a tool call?

An agent can call a tool on the first request and skip it when the same request comes from the cache. Save the request as one line, with its `tools`:

```json
{"id": "weather", "request": {"messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}], "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]}}
```

Restart your server and send it three times:

```bash
llm-cachecheck repeat weather.jsonl --model MODEL --passes 3 --in-a-row --base-url http://127.0.0.1:8080
```

The screen names the tool of each pass. This is the form for a call that was lost:

```text
  weather pass 1 differs, the later ones agree   cached tokens 0, then 175   tools called: get_weather, then none   changed: tool skipped
```

The last part says what changed: `tool skipped`, `other tool`, `arguments` or `wording`. The random call id, spaces and the order of the arguments do not count. No tool is ever run.

**To fail when the tool is not called at all**, put `"expect_tool": "get_weather"` beside `"request"` (new in 0.17.0). Otherwise two replies that both skip the tool count as the same and pass. With it, one missed call gives exit code 1, and the line ends with `expected: get_weather`.

**To check the arguments too**, add the values that you expect:

```json
{"id": "weather", "expect_tool": "get_weather", "expect_arguments": {"city": "Paris"}, "request": {...}}
```

A missing or different value gives exit code 1, even when every pass makes the same mistake. The line then ends with `wrong arguments: city`. More arguments than you named are fine, and so is an extra call of another tool. Arguments that are cut off always fail. Both fields stay in CacheCheck and are never sent.

**To run this on every release of your server**, add `--tools-only` (new in 0.16.0). Then only a changed tool call gives exit code 1, and another wording does not.

**To send exactly your request**, add `--as-is` in place of `--model` (new in 0.16.0). CacheCheck then adds no seed, no temperature and no token limit, so put the model name in the file.

**Then restart with the cache off and run it again.** If the calls still change, the cache is not the only reason.

## Check that the answer is right

A server can repeat a wrong answer. Put the right one beside the prompt (new in 0.18.0):

```json
{"id": "multiply", "prompt": "What is 17 times 23? Answer briefly.", "expect_answer": "391"}
```

```sh
llm-cachecheck repeat probe.jsonl --passes 3 --model example --base-url http://127.0.0.1:8080 \
    --answer '(-?\d+)\D*$'
```

`--answer` picks the part to compare, here the last whole number. Without it the whole reply must match. Another answer gives exit code 1, also when every pass gives the same one. A reply that was cut off, or that holds nothing for `--answer`, gives exit code 2. `expect_answer` stays in CacheCheck and is never sent.

## Check the cache pattern as well as the answers

A server can repeat an answer even if it ignores a request to bypass the cache.
For an optional check, give every input row an `expect_cache` field. It stays in CacheCheck.
Every prompt still goes to the server exactly as it would without the expectation.

For example, use two passes, one slot, an idle server with an empty cache and a prompt long
enough to reuse. In `probe.jsonl` put these three rows. Replace the text on all three lines
with the same longer prompt if the server needs one. The last row uses a llama.cpp option.
Substitute the appropriate request field for another backend.

```json
{"id":"prime","prompt":"Reply with the word READY.","expect_cache":["miss","hit"]}
{"id":"repeat","prompt":"Reply with the word READY.","expect_cache":"hit"}
{"id":"bypass","request":{"messages":[{"role":"user","content":"Reply with the word READY."}],"cache_prompt":false},"expect_cache":"miss"}
```

```sh
llm-cachecheck repeat probe.jsonl --passes 2 --model example --max-tokens 32 \
    --base-url http://127.0.0.1:8080 --out trial.json \
    --start "llama-server -m model.gguf --alias example --host 127.0.0.1 --port 8080 -np 1" \
    --cache-off="--no-cache-prompt"
```

The first pass asks for zero reused tokens, then a hit, then zero again. The second
expects the ordinary requests to hit again. Change that first list to `["miss","reported"]`
if the bypass can also clear the cache. A miss on the bypass request alone cannot show
whether the server retained data for later requests. This example checks reported use,
not which cache entry was used or how a backend implemented the option.

- `"full"` (new in 0.18.0) means that every token of the prompt came from the cache. vLLM and
  llama.cpp always compute at least the last token again, so use `"hit"` there. Reusing only a
  part is no fault, but then the run has not tested full reuse.
- `"hit"` means at least one reported cached token. `"miss"` requires an explicit zero.
  `"reported"` accepts either. A single value applies to every pass. Lists need one value
  per pass. The optional `--cache-off` run always expects a miss on **every** request.
- These checks use direct per-request counts with a positive prompt size. Failed requests,
  invalid counts, missing data and estimates from server-wide metrics are unverified.
  A mismatch or unverified request returns exit 2, even if the text changed. The report
  keeps the answer comparison. If the pattern matches, the usual answer and coverage
  checks still apply. Verify finish reasons before interpreting a change in a short reply.
- See `summary.cache_expectations` for totals and `probes.on` or `probes.off` for
  `expect_cache` and `cache_checks` by pass. The report contains replies. Keep it private.
  With no expectations, the original answer check can return 0 without cache measurements.

## When a first request is already a hit

If your prompts share instructions or opening words, a previous prompt can warm the next one.
Add `--restart-per-prompt` to start a new local process for each prompt and run all its passes
together. With `--cache-off`, the control gets its own fresh process too. For example, eight prompts
and three passes in both conditions require **16 server starts and 48 requests**. Start with a small
file. This mode requires `--start` and one request at a time. It cannot restart an existing endpoint.

Check the reported counts even after a restart. A server may load a persistent cache, or run warmup
requests of its own. A question mark in the per-prompt counts means a reading was missing.

## Servers with a plain completions endpoint

Use this to test a base model or to isolate cache behavior from chat formatting. Send one
string per line as `{"prompt":"..."}` or `{"request":{"prompt":"...","max_tokens":24}}`.
Keep whitespace inside the string. Each pass sends exactly that text to `/v1/completions`.
There is no appended answer, follow-up or automatic salt. A supplied `cache_salt` is reused
on every pass. Choose a fresh value for a new trial if your server supports it.

```sh
llm-cachecheck repeat prompts.jsonl --completions --model MODEL \
  --base-url http://127.0.0.1:8000 --passes 3 --in-a-row --max-tokens 24
```

This repeats the same request three times. Check the cached-token counts before calling
the first request cold or the next ones hits. Use a fresh server or the separate cache-off
run for a control. For chat messages, omit `--completions`. This option accepts a single
text completion per request, without streaming, prompt echo, suffixes or `--no-thinking`.

## Where does the text first change?

Add `--show-controls` to the command above. It prints one line per prompt, in file order. For example, with three passes:

```text
  1. First reply matches all controls. Matching replies on 2 hits (137/138 tokens reused each). Text first differs at character index 87. All finished with length.
```

Here the first 87 characters match. Indices count Unicode code points from zero. Both replies reached their output limit.
Try a larger limit to see how the replies end. A change in the finish reason alone can also appear even when the text matches.

This comparison needs the same prompt size throughout, zero cached tokens on the first request and in every control,
and at least two later hits with the same positive count. Missing counts stay unknown. The first reply must match all
controls, and the later hits must agree with one another. If a check fails, the line says why.
Equal counts alone cannot tell you which cache blocks the server used.

If any count comes from server counters, the line flags it as an estimate. Run on an isolated server.
Other requests can move those counters during your own request.

For a server exposing several counter series, the fallback pairs prompt and hit
counts by their full label set. Exactly one series must advance, by the request's
prompt size. An observed counter decrease, missing counter, label change during the request or
multiple moving series makes the estimate unavailable. An explicit count in
the reply still takes priority.

When multiple series are visible, `counter_series` identifies the series used for each estimate.
Numbers follow the order of first use within one server session. For example, counts of
0 then 256 on series 1 then 2 do not establish reuse on the same worker.
A question mark in the terminal or a null in the list means no series was
attributed. Labels stay private. These numbers cannot identify a physical
replica, detect a restart behind unchanged labels or certify a cache reset.
Check each worker's first visit separately before a benchmark.

The extra lines from `--show-controls` use the full text and finish reasons, even when `--answer` selects only part of each reply.
They leave the exit code, JSON report and shareable counts unchanged. This is a pattern in the replies.
Changing how a server batches the prompt can also change its answer. Try the same settings on the uncached
server when investigating a split.

## Good to know

- **Older vLLM versions, such as 0.11.0,** do not report a cached-token count of zero. The command then reads the token counters at `/metrics`, before and after each request. On a real 0.11.0 server these counters matched every request that we checked. We have not run this whole command on that version yet.
- **Give the server no other traffic.** Otherwise those counters do not count.
- **`--cache-off` starts the same command with one more flag.** If your answers also change without the cache, something else is moving them.
- **The report holds your answers.** The block at the end of the screen holds only counts, so you can share it.

## Did the server actually group the requests?

Sending several requests at once cannot establish that they entered the same model call. If your server records the scheduler decisions, [compare the serial and grouped runs](CONCURRENCY.md). The offline example also checks whether the server split a shared call into smaller internal batches.
