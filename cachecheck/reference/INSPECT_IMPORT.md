# From an Inspect AI sample to a restart test

A support agent makes three model calls. You want to know whether a restart
before call two changes either remaining reply. CacheCheck can prepare a
private replay plan directly from a completed Inspect log. It reads saved
requests, including recorded tool results, without contacting a provider or
executing the tools. A successful import only establishes that a sample
passed the checks below.

## Prepare a private environment

Use this stricter import when you have an independent request count or server ledger.
To select a sample interactively or import a history that was rewritten, start with
[replay import](INSPECT.md#replay-one-sample-after-a-restart). To check grades
instead of assembling a replay, use [compare](../INSPECT.md).
From the repository root, use a virtual environment on a private machine.
The native reader is optional. These are the versions exercised in the
integration test on Python 3.12.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install ./cachecheck "inspect-ai==0.3.298" "openai==3.73.0"
llm-cachecheck inspect import --help
```

The standard library workflows still run on Python 3.8 or newer. The tested
Inspect version requires Python 3.11 or newer in the same environment.
Run imports from a trusted local installation. The reader runs with Python
isolation, a temporary home, a limited environment, suppressed SDK output
and a block on Python socket connections.

## Capture a usable session

1. Choose one sample, one epoch and a restart position. Use a nonstreaming
   OpenAI-compatible chat completion with explicit temperature zero, one choice
   and a token limit. Disable Inspect's response cache and overlapping calls.
   Keep scorers or utility models out of this trajectory.
2. For a new evaluation, enable `--log-model-api` when authorized. Inspect
   can omit raw calls by default. See the [Inspect logging guide](https://inspect.aisi.org.uk/eval-logs.html).
   Do not enable full recording for private traffic without permission.
3. Count **every HTTP attempt** for the sample independently on the serving
   side. Retain the original attempt records, including failures. Do not
   derive the expected count from the log being tested.
4. Keep logs, requests, responses, ledgers and plans private. They may
   contain credentials or sensitive data in free text. The importer cannot
   detect every redaction or prove an export is unedited.

## Check without writing a plan

```sh
llm-cachecheck inspect import run.eval --sample-id example --epoch 1 \
  --expected 3 --target 2
```

Use a native `.json` log in place of `.eval` if appropriate. Success is
`valid_sample` with exit 0. Verify `model_calls`, `raw_calls` and `requests`
against the independent record. With exit 2, read `reason`, `position`
when available and `next_step`. The command never prints a sample, request
ID, prompt, output path or provider error.

| Example | What to do |
|---|---|
| Eight model calls, only five raw replies | Recapture with full raw API logging. Reconstructing from the transcript can drop request settings. |
| HTTP 429 followed by a successful retry | Preserve the failed run and repeat on a fresh server. The first attempt could have changed cache state. |
| No HTTP request IDs | Supply the original server ledger described below. A generated response ID alone cannot count HTTP attempts. |
| Tool arguments changed between calls | Compare the two original strings locally. If the transformation was intentional, explicitly select `--history transformed`. This preserves both strings and reports `history_status=unverified`. |
| Overlapping timestamps or response-cache reads | Repeat with one call in flight and with completed-response caching off. A serial replay cannot establish the original scheduler order. |

## Check an independent server ledger

The optional `--ledger` file has one UTF-8 JSON object per line in observed
execution order. The four required keys are shown below. This single line
illustrates the shape. Supply the entire session for an actual check.

```json
{"position":1,"status_code":200,"request":{"model":"example","messages":[{"role":"user","content":"Which color?"}],"max_completion_tokens":64,"temperature":0.0},"response_id":"chatcmpl-1"}
```

`response_id` is the chat reply's `id`. HTTP header IDs identify attempts
separately. The ledger checks each decoded request, its nested field order,
position, status and reply ID. It cannot authenticate a log or prove the
order of otherwise unrelated HTTP header IDs. Use the ledger whenever
available. Without one, CacheCheck requires a distinct successful HTTP ID
per event and reports `wire_ledger_checked=false`.

Inspect can reorder outer request keys, record an internal `x-irid` header
and represent omitted `tools` and `tool_choice` as null. CacheCheck omits
that header and those two null placeholders, rejects other header overrides
and restores outer field order from a matching ledger when supplied. It
preserves the recorded contents of tool arguments. Its checks cover decoded
JSON values. HTTP whitespace and transport headers are outside their scope.

## Save and replay

```sh
llm-cachecheck inspect import run.eval --sample-id example --epoch 1 \
  --expected 3 --target 2 --ledger server.jsonl --out plan.json
llm-cachecheck replay validate plan.json --history append-only
```

Saving requires a new private destination on POSIX. Add `--compact` for
long append-only sessions. Follow the [fresh-server replay procedure](REPLAY.md)
and keep the original baseline and all attempts. An import never establishes
that a warm replay will match, that a cold resume changes an answer or that
the agent would choose the same future actions.

## Scope and limits

- Supports completed, non-invalidated Inspect schema 2 logs with one
  unambiguous sample ID and epoch. Requires complete raw chat calls, agent
  origin, valid references and chronological, nonoverlapping events.
  Failed, retried, truncated, mixed-model and incomplete records are held.
- The input cap is 64 MiB. Compressed logs must have a complete header,
  at most 8,192 members, at most 128 MiB expanded and single-file samples.
  For a chunked archive, save a complete native JSON copy through Inspect
  and recheck it against the ledger. The reader uses the
  [Inspect Log File API](https://inspect.aisi.org.uk/reference/inspect_ai.log.html).
- Reconstructed call records are bounded at 8 MiB per row and 256 MiB
  overall. The usual [replay limits](REPLAY.md) also apply, including 2–128
  calls, 2 MiB per response and an 8 MiB plan. Keep any original that fails.
- Full logs and attachment expansion require local memory and scratch space.
  Use trusted logs. The reader runs as your user.
- The [integration test](../examples/inspect/check_inspect.py) generates real
  Inspect logs with a synthetic loopback chat server. From the repository
  root run the command below in the prepared virtual environment. It
  creates a new private directory. There is no hosted API or GPU requirement.

```sh
python -IB cachecheck/examples/inspect/check_inspect.py private-check \
  --check cachecheck/inspect_export.py
```
