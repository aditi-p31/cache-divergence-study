# LiteLLM logs: details

New here? Start with the [short guide](../CONVERT.md).

`llm-cachecheck-replay import` needs a trace with one row per model call. See
[REPLAY.md](../REPLAY.md). `llm-cachecheck-convert` makes that trace from a log
that LiteLLM wrote through a small callback. It works offline and sends nothing.

A replay means something only if it sends the request your application really
sent. So the command copies the logged body and never fills in a missing part.
If the log does not hold the sent body and the answer, the command stops.

| Log | Result |
|---|---|
| LiteLLM with the `RequestLog` callback | Converted |
| LiteLLM's standard logging payload on its own | Refused. It is not the sent request |
| OpenTelemetry spans | Refused. They lose parts of the request |

If your application does not use LiteLLM, record its calls between the application
and the server. See [RECORD.md](../RECORD.md).

## Install it

It needs version 0.8.0 or newer:

```sh
python3 -m pip install -U llm-cachecheck
```

## Try it on the stored log

The log is a file of this repository, with made-up content. Get a copy (about 2 MB):

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/aditi-p31/cache-divergence-study
cd cache-divergence-study && git sparse-checkout set cachecheck && cd cachecheck
```

Then run in this folder:

```sh
llm-cachecheck-convert examples/request_logs/litellm_calls.jsonl --session openai-tool --expected 3 --target 2 --out trace.jsonl
llm-cachecheck-replay import trace.jsonl --expected 3 --target 2
llm-cachecheck-replay import trace.jsonl --expected 3 --target 2 --out converted-plan.json
```

The first command writes `trace.jsonl` and prints the second command. The second
reports `valid_trace`. The third saves the plan. In REPLAY.md it is called `plan.json`.
The third does not overwrite an existing file. The reason is then
`file_or_transport_error`.

Without an install, use `python3 log_convert.py` and `python3 replay.py`. The printed
command then has the full path of `replay.py`. If `llm-cachecheck-replay` is not on your
`PATH`, it starts with the path of the environment's Python.

## Log your own calls

```python
import litellm
from llm_cachecheck.litellm_logger import RequestLog

litellm.callbacks = [RequestLog("calls.jsonl")]

messages = []
for question in ("Which season follows winter?", "And the next one?"):
    messages.append({"role": "user", "content": question})
    reply = litellm.completion(
        model="hosted_vllm/YOUR-MODEL", api_base="http://127.0.0.1:8000/v1",
        messages=messages, temperature=0, max_tokens=256,
        litellm_session_id="support-1", max_retries=0, num_retries=0)
    messages.append({"role": "assistant", "content": reply.choices[0].message.content})
```

Then convert it. Two calls were made, and the restart comes before the second:

```sh
llm-cachecheck-convert calls.jsonl --session support-1 --expected 2 --target 2 --out support-1.jsonl
```

A session needs at least two calls. Check that `calls.jsonl` grows by one row per
call. LiteLLM hides an error that happens while it logs a call. A full disk can cut the last
row. The next start of your application begins a new line, so the other rows stay good. The
command names the line that was cut (`invalid_data`). Delete that line and run it again.

- Give every call of one conversation the same `litellm_session_id`. Without it
  LiteLLM gives each call its own random id, and the command cannot tell which
  calls belong together.
- Append the answer as a plain dictionary, as above. For a tool call also copy
  `tool_calls`, with `id`, `type` and `function` for each call. If you append
  LiteLLM's message object, LiteLLM can send its own field
  `provider_specific_fields` to the server. This happens with replies shaped like
  those of vLLM 0.35.0. The import check refuses such a request with
  `unsupported_assistant_field`.
- If the answer has separate thinking text and you do not send it back, the
  import check says `history_answer_changed`. See `--history transformed` in
  REPLAY.md.
- Turn off both kinds of retry. `max_retries` belongs to the client below LiteLLM,
  and its retries are not logged. `num_retries` belongs to LiteLLM, and it can also
  be set for all calls with `litellm.num_retries`. The callback counts how often
  LiteLLM sent a call. More than once is refused with `retried_call`.
- The result says `"servers": "one"` if the log shows that all calls went to one server
  address. The callback logs only a hash of the address. A log of an earlier version of
  the callback has none. The result then says `"not_recorded"`.
- The result says `"hidden_retries": "none_seen"` if LiteLLM sent every call once
  and `max_retries` was 0. Otherwise it says `"possible"`.
- The replay has its own rules, for example temperature 0 and a token limit in
  every request. REPLAY.md lists them.
- LiteLLM writes the log from another thread. Wait a moment before the program
  ends.

You can also copy the file `examples/request_logs/litellm_logger.py` into your
application. The callback writes the request body, the answer, times and ids. It
leaves out extra request headers. If message logging is off in LiteLLM, it leaves
out the content too, and the log cannot be converted. The log holds every prompt
and answer, so keep it private. On POSIX a new log is readable by its owner only.

## Options

| Option | Meaning |
|---|---|
| `--expected N` | Number of model calls in the session. Take it from your own run record, not from the log |
| `--target N` | First request after the restart, numbered from 1 |
| `--session ID` | Needed if the log holds more than one session |
| `--history transformed` | Passed to the import check. See REPLAY.md |
| `--out FILE` | New trace file. An existing file is never overwritten |

The session id is `session_id` in LiteLLM's payload if it is filled, else
`trace_id`. LiteLLM puts your `litellm_session_id` in `trace_id` unless
`request_correlation_in_logs` is on.

The limits are 16 MiB for one log line and for the trace, and 256 MiB for the log.

## When it refuses

Exit 0 means that the trace was written and the import check accepted it. Exit 2
means that no file was written. The output then has a fixed `reason`, and the
`line` in the log or the `position` of the request. It never shows content.

| Reason | Meaning |
|---|---|
| `sent_body_not_recorded` | The row has no sent body |
| `answer_not_recorded` | The row has no answer text |
| `opentelemetry_spans_lose_request_parts` | The file holds OpenTelemetry spans |
| `unrecognized_log_format` | The row has another shape |
| `not_a_chat_completion` | For example an embedding call |
| `answer_of_another_call` | The row has two reply ids, and they differ. See below |
| `reply_in_two_sessions` | Another session of the log has the same answer with the same `id` and the same `created`, for example from the cache of a gateway |
| `mixed_servers` | The calls of the session went to two servers or two providers. A replay uses one address only |
| `streamed_call`, `failed_call`, `retried_call` | The session has such a call |
| `answer_from_litellm_cache` | LiteLLM answered from its own cache, so the server saw no request |
| `provider_not_tested` | The provider is not `openai` or `hosted_vllm` |
| `content_redacted` | LiteLLM replaced content in the log |
| `mixed_sessions` | More than one session. Use `--session` |
| `session_not_found`, `missing_session_id` | No call has this id, or a row has no id |
| `ambiguous_session` | The id is a session id in one row and a trace id in another |
| `fewer_calls_than_expected`, `more_calls_than_expected` | The number of calls is not `--expected` |
| `calls_overlap_or_out_of_order` | A call starts before the one above it ended. Rows are never sorted |
| `log_too_large`, `invalid_times` | The log is too large, or has no usable times |
| `output_file_exists` | The file given to `--out` is already there. Choose another name |
| `file_error` | A file cannot be read or created |

Other reasons come from the import check, for example `unsupported_request` for a
field that the replay does not accept.

A row has the reply id twice: in LiteLLM's payload and in the answer. In the stored log both
are equal in all 36 calls, 18 with `openai` and 18 with `hosted_vllm`. So for these two
providers the command refuses a row in which they differ. If the payload has no id, there is
nothing to compare, and the row is accepted.

## What was tested

On 2026-12-21, with litellm 1.114.2 and openai 3.74.1 on Python 3.12.13, against
a small fake server that wrote down each body it received and each answer it sent.
For the providers `openai` and `hosted_vllm`, one plain session and one session
with a tool call were logged and converted. This was done with three shapes of
reply: a minimal one, one with the fields of vLLM 0.35.0 and one with the fields
of llama.cpp v1.2.0, both copied from the source code. All 36 converted requests
had the same values in the same field order as the received bodies. All 36
answers had the same values as the sent ones.

Not tested: a real vLLM, llama.cpp or other model server, the LiteLLM proxy, other
providers, other LiteLLM versions, and sessions logged from asynchronous calls.
For those only the logging of single calls was tried.

## Why the standard payload is not enough

LiteLLM's standard logging payload has `messages` and `model_parameters`. That is
what the caller asked for, not what LiteLLM sent. In three stored calls the two
differ, and nothing in the payload says so:

- `chat_template_kwargs` in `extra_body` was sent, but is not in the payload.
- `user` is in the payload, but was not sent.
- For `hosted_vllm`, `strict` in a tool is in the payload, but was not sent.

## Why OpenTelemetry spans are refused

This is about spans from `opentelemetry-instrumentation-genai-openai` 1.4b0, the
OpenTelemetry project's package for the OpenAI Python client. By default they
hold no messages. Capture is opt-in, through
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY` or an argument of
`instrument()`.

With capture on, five pairs of different requests gave spans that were the same
except for the response id, times and span ids. The two requests of a pair
differed only in this:

1. `max_tokens` or `max_completion_tokens`.
2. With or without `chat_template_kwargs`.
3. With or without `tool_choice` and `parallel_tool_calls`.
4. With or without `strict` in a tool.
5. The spaces in the arguments text of an earlier tool call.

So a span cannot show which request was sent, or that a part is missing. If you
use OpenTelemetry, log the request bodies as well.

## What this cannot tell you

- Whether the log is complete. A call that was never logged leaves no trace. Only
  your own run record gives the expected count.
- Whether a request was repeated below LiteLLM, for example by a gateway. The value
  `none_seen` covers only LiteLLM and its client.
- What a gateway or proxy between LiteLLM and the model server changed, and to which
  server it sent each call.
- What LiteLLM gave your application. The trace holds the answer as LiteLLM
  received it. LiteLLM can change it, for example by moving thinking text to
  another field.
- Request headers. They are not part of the trace.
- Whether the cache changed an answer. Only the replay on your own server tests
  that.
