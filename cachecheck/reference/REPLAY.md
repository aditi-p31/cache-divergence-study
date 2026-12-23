# Replay reference

Every option, rule and limit. New here? Start with the [front page](../README.md).

Use this check when a workflow may resume partway through a sequence of model
requests. Choose the first request after the restart as the **target**.
CacheCheck compares the responses from that point on, using the same saved
requests in both runs. It reports the first response that differs consistently.

| Run | Fresh server receives | Required cache reading at the target |
|---|---|---|
| Warm control | All requests, starting at request 1 | Positive |
| Cold resume | Target through the last request | Zero |

Both runs must start with zero cached tokens on their first request. The same
server configuration, including prefix caching, stays enabled for both runs.
Only the request history changes. CacheCheck never feeds a newly generated
answer into the next request. It sends recorded tool results as text and never
executes a generated tool call.

## Try it offline

From `cachecheck/` in this checkout, use Python 3.8 or newer.

```sh
python3 replay.py demo
python3 replay.py validate examples/session_replay/plan.json
python3 replay.py validate examples/session_replay/tool-plan.json
```

After installing this checkout, substitute `llm-cachecheck-replay` for
`python3 replay.py`. The installed demo needs no example files. It exits 0
when it reproduces a synthetic difference. The nested `report` has
`exit_code` 1 and `first_difference` 2. Only `run` sends requests.

## Import a recorded session offline

Suppose a support bot looked up an order, then restarted before answering
the customer. Replay needs the original requests, including the saved lookup
result, and the original answers. You can check an ordered export first,
before provisioning a server.

Export a single session as UTF-8 JSON Lines. Use one object per request with
exactly these four fields. Keep the export and the resulting plan private.

| Field | What to record |
|---|---|
| `session_id` | Same nonempty string on every line |
| `position` | Original one-based request number, consecutive from 1 |
| `request` | Full nonstreaming chat completion body, with the original field order |
| `response` | Completed reply with a unique `id`, matching `model` and a single finished choice in `choices` |

Use the original execution order and get the expected count from the
independent run record. Exclude headers and transport credentials. Never
sort, deduplicate, silently drop retries or renumber a partial export. Verify
separately that the trace includes every model call and no retries, failures
or truncations. Position checks cannot detect an already edited export.

Retries can warm the cache even if the final answer looks complete. Import
checks these optional fields directly inside `response` in both history modes.
Every supplied field must agree with a successful first attempt.

| Field | Required value when present |
|---|---|
| `status` | String `"completed"` |
| `status_code`, `http_status` | Integer `200` |
| `retry`, `is_retry`, `retried` | Boolean `false` |
| `retries`, `retry_count`, `num_retries` | Integer `0` |
| `attempt`, `attempts`, `attempt_count`, `attempt_number`, `num_attempts` | Integer `1` |

Missing fields cannot establish that a call succeeded on its first attempt.
Check the original run record for any other retry or failure indicators.

For a self-contained rehearsal, run this Python example from `cachecheck/`.
It wraps the two invented requests and answers from the order lookup example.

```python
import json
from pathlib import Path

source = Path("examples/session_replay/tool-plan.json")
example = json.loads(source.read_text(encoding="utf-8"))
with open("example.jsonl", "x", encoding="utf-8") as out:
    for number, request in enumerate(example["requests"], 1):
        reply = dict(id=f"demo-{number}", model=request["model"],
                     choices=[example["baseline"][number - 1]])
        row = dict(session_id="support-demo", position=number,
                   request=request, response=reply)
        print(json.dumps(row), file=out)
```

```sh
python3 replay.py import example.jsonl --expected 2 --target 2
python3 replay.py import example.jsonl --expected 2 --target 2 --out plan.json
python3 replay.py validate plan.json --history append-only
```

The first command reports `valid_trace` without creating a file. The second
reports `plan_written` and saves the requests and original `choices[0]` as
a version 1 plan with a baseline. It preserves request values and key order
while normalizing JSON whitespace and number formatting. The command
creates owner-only files on POSIX and refuses overwrites.
If a row fails, exit 2 includes a fixed `reason` and one-based
`position`, without the request or response. A missing row at the end points
to the next expected position. The trace limit is 16 MiB. The normal 2 MiB
response and 8 MiB plan limits also apply.

If a request number would change value when saved, import stops with
`request_number_precision_loss`. This includes numbers inside tool schemas.
For example, `1.000` may be saved as `1.0`, but rounding `0.99999999999999999`
to `1.0` would change the request. Keep the original trace intact. This
check applies to imported requests only.

**History checks.** Import defaults to `--history append-only`. Each new
request must begin with the prior message list, followed by the prior
recorded assistant turn and new input. The check compares assistant text,
reasoning, name and ordered tool calls including their original IDs and
exact argument strings. It rejects skipped assistant turns. `history_status:
append_only` describes consistency between recorded requests. It cannot
verify a tool's real result, the first request's prehistory or an agent's
subsequent actions.

If the original application intentionally summarized or rewrote the history,
use `--history transformed` on import and retain its `history_status: unverified`
report. This skips only the check between adjacent requests. It keeps the
individual requests unchanged and still checks each request's tool linkage.
Plain `validate` keeps the original plan checks. Add `--history append-only`
to recheck continuity against a saved baseline. Keep the import report with
the plan because the plan itself does not store a history verdict.

Historical replies can omit usage or cache readings. If usage or timings
are supplied, include positive prompt and completion counts in `usage`.
Any reported fingerprint must remain consistent across the trace. Historical
readings never stand in for measurements from the new warm and cold runs.

## Prepare a private plan

Use the [two-request example](../examples/session_replay/plan.json) or the
[tool history with a baseline](../examples/session_replay/tool-plan.json) as a
format reference. Both use invented data. The latter deliberately fixes the
expected responses, so a real model can easily miss that baseline.

Export **one sequence per plan** from a trusted trace. Keep it in a private
directory. A plan is a UTF-8 JSON object with these keys.

| Key | Value |
|---|---|
| `schema_version` | Integer `1` |
| `target` | One-based request position from 2 through the last position |
| `requests` | Ordered list of 2–128 original chat completion request bodies |
| `baseline` | Optional list of the original `choices[0]` objects, one for every request in order |

Include the entire original request at the target, with all messages, tools
and recorded results that the original server received. Preserve field order
and values. Use a different plan for each target. Include a baseline to
check reproduction of the original responses, even before the target. Verify
separately that each original response completed successfully, with no request
truncation or workflow errors. CacheCheck cannot recover omitted history or
infer which templates, weights or server settings produced a trace.

The supported request subset is intentionally explicit.

- Use the same nonempty `model` on every request, `temperature: 0`, and
  exactly one of `max_tokens` or `max_completion_tokens` from 1 through 16,384.
- Supply `messages` with string content. Roles can be `system`, `developer`,
  `user`, `assistant` or `tool`. An assistant turn follows a user or tool
  result. The final message is a user prompt or tool result.
- Function tools support `tools`, `tool_choice` and `parallel_tool_calls`.
  Resolve every prior call ID exactly once with a matching tool result.
  An assistant calling tools may have null content. Use JSON object strings
  for function arguments and inline parameter schemas without references.
  The checker validates call structure and linkage. Application-specific
  validation of arguments against a tool schema remains with the operator.
- Optional fields include a signed 64-bit `seed`, `stream: false`, `n: 1`,
  `cache_prompt: true`, `top_p: 1`, zero frequency or presence penalties,
  `stop` (null, a nonempty string or up to four such strings) and
  `response_format` with just `type` equal to `text` or `json_object`.
- For servers using a thinking switch, `chat_template_kwargs` can contain
  just `enable_thinking` with a boolean value. Replay preserves that setting.
- Keep authorization, headers, URLs and runtime settings outside the plan.
  Additional request fields, duplicate JSON keys, nonfinite numbers and
  unsupported content types block the run. Avoid silently dropping options
  from an incompatible trace. Collect a new baseline with supported settings.

## Run on a controlled local server

`llm-cachecheck-replay run-all` does steps 3 and 4 for you. It starts your server
with the command you give, waits until it is ready, stops it after each run, and
compares. It stops only the server that it started, and it refuses to begin if
another server already uses the port. The exit code is 1 if an answer changed in
any conversation, 2 if there is no verdict for at least one, and 0 otherwise. The
folder of `--out-dir` must be new. It gets one receipt and one server log per run.

To do it yourself:

1. Save your plan as `plan.json` in a new private directory. From there run
   `llm-cachecheck-replay validate plan.json`. Retain a trusted copy of the
   plan and record the CacheCheck version.
2. Pin the model, tokenizer, template, server build, hardware, precision,
   context length and decoding settings. Use one isolated worker with prefix
   caching enabled, external tools and forwarding disabled, no other traffic,
   no output cache and no persistent prompt state. Confirm the server will
   process all inputs without truncation. A loopback address alone cannot
   establish how a local service handles the data.
3. **Start a fresh, empty server before each row** in the table below.
   Run only that row, confirm exit 0 and `status: recorded`, then stop the
   server. Check the server logs privately for fresh execution. The
   `run` command never starts, stops or resets a process. An individual `run` records one
   receipt and cannot establish a result on its own.

For example, set `URL=http://127.0.0.1:8080/v1` in a POSIX shell. Each row
uses the same endpoint after a fresh start. Use a new output name each time.

| Order | Command for one fresh server |
|---|---|
| 1 | `llm-cachecheck-replay run plan.json --arm warm --base-url "$URL" --out w1.json` |
| 2 | `llm-cachecheck-replay run plan.json --arm cold --base-url "$URL" --out c1.json` |
| 3 | `llm-cachecheck-replay run plan.json --arm cold --base-url "$URL" --out c2.json` |
| 4 | `llm-cachecheck-replay run plan.json --arm warm --base-url "$URL" --out w2.json` |

Compare the receipts offline after all four runs.

```sh
llm-cachecheck-replay compare plan.json w1.json c1.json c2.json w2.json
```

Use equal numbers of warm and cold runs, from 2 to 16 each. Alternate the
order across sequences to reduce order effects. Record every attempted run
and any exclusions. Repeat the complete comparison if you change the setup.

## Read the decision

| Exit | Comparison status | Interpretation |
|---|---|---|
| 0 | `agreement` | Compared responses matched on this fixed sequence. |
| 1 | `difference` | A repeatable difference appeared at `first_difference`, numbered in the original plan. |
| 2 | `inconclusive` | Review `reason`. Reject the comparison until the problem is understood. |

The JSON includes `schema_version` and `tool_version`. A supplied baseline
must match every warm answer. Otherwise `control_changed` gives the first
mismatch as `first_control_difference`. Without a baseline,
`baseline_status: unverified` limits the result to comparing the new runs.
A matched baseline refers to warm answers. Use the separate history check
above to establish whether the saved inputs carry forward earlier turns.

The comparison checks assistant text, any supplied reasoning text, assistant
name, finish reason and ordered function names and exact argument strings.
Generated tool-call IDs are ignored in output comparisons. Whitespace in
arguments counts. A textual difference may be harmless. After divergence,
later responses still follow the original inputs, so this experiment cannot
predict a live agent's future actions, final score or task success.

A positive cache reading can reflect only a shared system prefix. Inspect
`warm_target_cached_tokens` alongside `target_prompt_tokens` and your server
logs. The check does not establish which bytes were reused or prove that
caching caused an output change. Later requests on the cold path may have hits.

## Troubleshooting and privacy

- **Connection.** The command accepts HTTP on `127.0.0.1` or `[::1]` with an
  explicit port and optional `/v1`. It posts to `/v1/chat/completions` with a
  120-second socket timeout, no proxy, API key, redirect or automatic retry.
  Limits are 8 MiB per plan, 2 MiB per response and 256 KiB per receipt.
- **Response.** Require one completed assistant choice with `stop` or
  `tool_calls`, exact model identity, a unique response ID across every run,
  positive prompt and completion counts, and a stable `system_fingerprint`
  if reported. With `fingerprint_status: unavailable`, verify serving identity
  independently. A server that restarts its response ID counter may produce
  `duplicate_response_id`. New IDs alone cannot prove fresh execution.
- **Exposure.** Each response needs `usage.prompt_tokens_details.cached_tokens`
  or `timings.cache_n`. If both are present they must agree. Missing readings
  never count as zero. For llama.cpp timings with `cache_n`, `prompt_n`
  measures newly processed input tokens and `predicted_n` measures generated
  tokens. Conflicting totals block the run.
- **Repeats.** Within each arm, output and prompt, completion and cache counts
  must repeat exactly at every position. Prompt counts must match between
  arms for the same request. Investigate traffic, batching, defaults and
  server state when `unstable_repeats` appears. A failed run may leave an empty
  reserved receipt. Retain it privately and retry with a fresh filename.
- **Data handling.** Treat plans, server logs and receipts as sensitive.
  New receipt files are owner-only on POSIX. They contain digests and token
  counts, with no raw prompts or answers. Short values can be guessed from
  digests. Checksums can detect accidental edits and mix-ups but cannot
  authenticate the operator or server. Keep original files unchanged,
  including JSON field order, and review any aggregate report before sharing.
