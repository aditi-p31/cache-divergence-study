# Doctor reference

Every option, field and limit. New here? Start with the [short guide](../DOCTOR.md).

Use `llm-cachecheck doctor` with saved, nonstreaming chat responses. All checks
run offline. The command never opens a network connection, starts a server
or changes a captured response. Keep the original files private.

```sh
llm-cachecheck doctor
llm-cachecheck doctor demo
```

The first command prints the installed version, Python version and a next step.
The demo joins three **synthetic** observations in memory. Expect two readings
from independent events only, one agreement with the API and a nested
`preflight_passed` result. Neither command checks a live deployment.

## Start with the raw replies

Use a separate disposable test session. Save one sufficiently long request as
`request.json`. Keep its model, template, decoding, context length and input
identical. Send it twice, serially, on a fresh isolated process with prefix
caching enabled. Then start a fresh process with caching disabled and send it
once. Save the three original JSON replies **before** any SDK supplies defaults.
Verify the requests, process identities, routing and effective settings separately.

```sh
llm-cachecheck doctor preflight request.json first.json repeat.json off.json
```

A pass requires measured zero, positive reuse and measured zero, respectively.
The [serial check](../examples/serial_trial/README.md) also verifies distinct response
IDs, model, consistent serving fingerprint when present, prompt length and
complete replies. A direct preflight cannot prove the saved request produced
each reply. Restart all processes before collecting actual observations.

| Finding | What to check |
|---|---|
| `missing_cache_count` | Look at the indicated reply. Preserve missing values. Use the join below if independent per-request counts exist. |
| `invalid_cache_count` or `count_conflict` | Inspect the original counters, units, response IDs and backend route. Keep conflicting originals. |
| `first_not_cold` or `off_hit` | Check for prior traffic, a shared cache or traffic routed to the wrong process. |
| `repeat_missed` | Confirm the prefix is long enough for at least one cache block. Check routing, batching and eviction. |
| `duplicate_response_id`, `order_changed` or `incomplete_coverage` | Inspect retries, skipped requests and interleaved traffic. Preserve every attempt. Repeat on isolated processes if ambiguous. |
| `scope_changed` | Check the run, process and cache policy in both independent exports. |
| `invalid_request` | The request needs `"temperature": 0`, one token limit and no streaming. |
| `unverified_attempt` | The reply reports an unsuccessful HTTP status, a retry or malformed attempt metadata. An earlier attempt may have warmed the cache. Repeat with a fresh process and check the independent request log. |
| `invalid_reply` or `missing_usage` | Save the complete raw reply, with one answer and its token counts. |
| `request_changed` or `fingerprint_changed` | The request, model, prompt length or build is not the same in every reply. |
| `invalid_engine_event` or `invalid_capture` | Check the fields of the two exports, see the sections below. |
| `invalid_arguments`, `invalid_input` or `private_output_failed` | Check the options, the JSON files and the output path. An existing file is never replaced. |

**vLLM 0.11.0.** The stock nonstreaming chat handler can omit a measured zero
even with prompt token details enabled. A missing field, a launch flag, a global
hit rate or a change in latency cannot establish a per-request zero. If no
independent per-request record exists, repeat with [verified counter
reporting](../examples/serial_trial/VLLM_011.md) or use [descriptive stability
analysis](STABILITY.md) without making a claim about cache exposure.

## Join independent engine readings

Use this only with a trusted runner and engine logs. Export two UTF-8 JSON
Lines files in a protected directory. Each line must be one complete object
with exactly the fields below. Keep the raw service logs and captures unchanged.
Never derive the engine event from the API reply or from aggregate metrics.

| In both files | Meaning |
|---|---|
| `run_id` | Unique, fixed experiment ID across all records. |
| `engine_id` | Identity of the actual process launch. Distinguish restarts even on the same device. Use a different ID for each condition. |
| `condition` | `on` or `off`. Confirm each launch's effective prefix-cache state. |
| `ordinal` | One-based execution position across this whole run, including the switch of processes. Log independently on both sides. |

| Capture file only | Meaning |
|---|---|
| `request` | Original serial chat request object, with field order preserved. |
| `response` | Raw API reply object with a unique `id`, matching model, usage and one completed assistant answer. |

| Event file only | Meaning |
|---|---|
| `response_id` | API response ID linked one-to-one to a completed engine request through a trusted service trace. |
| `request_sha256` | Digest of the actual original request seen by the service. Use `llm_cachecheck.serial_trial.digest(request)` on the independently captured object. |
| `model` | Served model name as reported in the reply. |
| `prompt_tokens` | Positive integer equal to the API prompt count. |
| `cached_tokens` | Explicit measured integer from zero through `prompt_tokens`. |

Write captures in execution order. Event file order can differ because the
join uses response IDs and verifies the ordinal. Only one contiguous session
per condition is supported. The preflight requires exactly `on, on, off` with
one identical request. A general join accepts one or both conditions. Supply
the original planned count using `--expected` so paired omissions are caught.
Do not infer it from a partial export.

```sh
llm-cachecheck doctor join captures.jsonl events.jsonl --preflight
llm-cachecheck doctor join trial.jsonl engine.jsonl --expected 60
```

For a real collector, the following Python fragment illustrates the mapping.
Use independent service evidence for the process, order, request and observed
count. Only completed, fresh attempts with verifiable execution order qualify.
If the service records use different IDs, retain the original one-to-one
mapping. Stop if an attempt is missing, retried, shared between workers or
ambiguous. Do not discard rows to make the comparison pass.

```python
import json
from llm_cachecheck import serial_trial

# Inside the runner, append every attempt to a private capture stream.
capture = dict(run_id=run_id, engine_id=launch_id, condition=arm,
               ordinal=position, request=request, response=raw_reply)
captures.write(json.dumps(capture, allow_nan=False) + "\n")

# In a separate exporter, map independently observed service records.
event = dict(run_id=trace.run_id, engine_id=trace.launch_id,
             condition=trace.cache_policy, ordinal=trace.execution_position,
             response_id=trace.api_response_id, model=trace.served_model,
             request_sha256=serial_trial.digest(trace.original_request),
             prompt_tokens=trace.prompt_tokens, cached_tokens=trace.cached_tokens)
events.write(json.dumps(event, allow_nan=False) + "\n")
```

If required trace fields are unavailable, this join cannot be verified. It
cannot detect a false claim repeated in both inputs, authenticate a log, infer
concurrency or prove that a cache hit caused an answer change.

## Use a verified join

By default the command prints only fixed guidance, aggregate counts and,
for preflight, the three measured token counts. It omits prompts, answers,
paths, IDs and digests. Exit 2 means inconclusive. Exit 0 with `joined` means
the supplied counts and identities were reconciled. A general join does not
check outcome stability or whether every enabled request hit the cache.

To keep **private derived copies** on POSIX, specify a new file in a protected
directory on a filesystem supporting hard links. The command validates both
complete inputs before creating the destination. Existing paths are never
replaced.

```sh
umask 077
llm-cachecheck doctor join trial.jsonl engine.jsonl --expected 60 --out derived.jsonl
```

Each output row contains the capture fields plus `count_source`. For
`corroborated`, the API count already agrees. For `engine_only`, the derived
reply includes the measured engine value in
`usage.prompt_tokens_details.cached_tokens`. All other fields are retained.
Keep this source label alongside any downstream analysis. The file contains
sensitive original text. Do not send it or include it in shared logs.

For a [custom serial runner](../examples/serial_trial/README.md#use-your-own-runner),
supply the derived row's `request`, `response` and `condition` to
`serial_trial.from_chat` with the original plan, probe metadata, settings and
your existing parser's result. For version 2, also pass the session fields
returned by `serial_trial.start_session` for the corresponding server launch.
Freeze them before collection and retain the launch-to-session mapping
privately. The joined file is an intermediate capture.
The serial checker still needs its frozen plan and normalized observation files.

**Scope.** Use the serial protocol's greedy, nonstreaming, single-response
text subset. For joins, response IDs, run IDs, engine IDs and model names are limited
to 256 printable characters. Direct preflight reads up to 2 MiB per JSON
file. Join supports up to 8,192 requests and 32 MiB per file with limits of
4 MiB per capture line and 8 KiB per event line. Keep deployments with
different settings in separate trials.
