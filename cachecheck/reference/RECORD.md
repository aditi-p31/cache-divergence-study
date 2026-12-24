# Recorder: details

New here? Start with the [short guide](../RECORD.md).

`llm-cachecheck replay import` needs a trace with one row per model call. See
[REPLAY.md](../REPLAY.md). `llm-cachecheck record` makes that trace while your
application runs. It is a small pass-through between the application and its
OpenAI-compatible server:

```
application  ->  llm-cachecheck record  ->  model server
```

It works at the level of HTTP, so the language and the framework do not matter. You
only change the base URL. The request and reply bodies are passed on unchanged.

## Install it

It needs version 0.8.0 or newer:

```sh
python3 -m pip install -U llm-cachecheck
```

It needs Python 3.8 or newer and no other package. Without an install, use
`python3 record.py` and `python3 replay.py` in the folder `cachecheck/`. The printed
import command then has the full path of `replay.py`, so it works from any folder. If
`llm-cachecheck replay` is not on your `PATH`, for example in an environment that is not
active, the printed command starts with the path of that environment's Python.

## Try it without a model

The stand-in server is a file of this repository. Get a copy (about 2 MB):

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/aditi-p31/cache-divergence-study
cd cache-divergence-study && git sparse-checkout set cachecheck && cd cachecheck
```

Use three terminals in this folder. In the first, start the stand-in server. It gives
made-up replies:

```sh
python3 examples/recorder/stand_in.py 8080
```

In the second, start the recorder:

```sh
llm-cachecheck record --upstream http://127.0.0.1:8080/v1 --out recording
```

In the third, run a conversation of three turns. This uses only the standard
library. The one line that belongs to the recorder is the address.

```sh
python3 - <<'END'
import json
from urllib.request import Request, urlopen

base_url = "http://127.0.0.1:8900/v1"       # the recorder
messages = []
for question in ("Which season follows winter?", "And the next one?", "And after that?"):
    messages.append({"role": "user", "content": question})
    body = {"model": "made-up-model", "messages": messages, "temperature": 0, "max_tokens": 64}
    request = Request(base_url + "/chat/completions", json.dumps(body).encode("utf-8"),
                      {"Content-Type": "application/json"})
    with urlopen(request) as reply:
        answer = json.load(reply)["choices"][0]["message"]
    messages.append({"role": "assistant", "content": answer["content"]})
    print(answer["content"])
END
```

Then press Ctrl-C in the second terminal. The recorder prints one line of JSON and
the import command:

```
Next: llm-cachecheck replay import recording/trace-1.jsonl --expected 3 --target 2 --out recording/trace-1-plan.json
```

Run it. It reports `plan_written` and saves the plan next to the trace. In
REPLAY.md it is called `plan.json`. An existing file is not overwritten. The reason is
then `file_or_transport_error`.

## Record your own application

1. Start the recorder with `--upstream` set to the base URL that your application
   uses now.
2. Set the base URL of the application to the address that the recorder prints. The
   path stays the same. With the OpenAI Python client that is
   `OpenAI(base_url="http://127.0.0.1:8900/v1")`.
3. Turn off streaming and retries. Use temperature 0 and a token limit in every
   request. REPLAY.md lists what a replay accepts. If the output later says
   `reply_compressed`, let the application send `Accept-Encoding: identity`. The OpenAI
   Python client asks for gzip on its own. There, use
   `OpenAI(..., default_headers={"Accept-Encoding": "identity"})`.
4. Run one conversation, then stop the recorder with Ctrl-C. Try two turns before a
   long run. The import rules are checked only at the end, and most refusals need a new
   recording.
5. Compare the number of calls in the output with your own run record. Set
   `--target` to the first request after the restart that you want to test.

## One conversation or several

A trace holds one conversation, and each request must continue the one before it.
The recorder does not guess which calls belong together. Two conversations can
start with the same messages, and a wrong guess would give a wrong trace. So:

- Without a name, all calls of a run are one session. If they are not one
  conversation, there is no trace, and the reason is `not_one_conversation`. With
  `--history transformed` this is not checked. Name every conversation then.
- If the application has several conversations, name each one with the header
  `X-CacheCheck-Session`. Each name gets its own trace. The recorder removes this
  header, so the server never sees it. A name has up to 128 printable ASCII
  characters.

A header was chosen because it can differ from call to call with one client object:

```python
client.chat.completions.create(..., extra_headers={"X-CacheCheck-Session": "support-1"})
```

If the application shortens or rewrites its history, or leaves out thinking text
that the server sent, use `--history transformed`. REPLAY.md says what this leaves
unchecked. The option works only at the start. After a refusal with
`history_answer_changed`, record again with it.

## What it writes

`--out` names a new folder. The command never overwrites one.

| File | What it holds |
|---|---|
| `calls.jsonl` | One row per call in the order the calls ended. Usable calls with both bodies, the others with only the reason |
| `trace-1.jsonl`, `trace-2.jsonl` | One trace per usable session, numbered by first call |

If a file with the name of a trace is already in the folder, it is kept. That session has no
trace then, and the reason is `output_exists`.

A trace appears only after a normal stop, and only if the check of
`llm-cachecheck replay import` accepted it. The first line of `calls.jsonl` says
`"state":"incomplete"` until all traces are there. That line becomes `"complete"` as the
very last step. The import check refuses `calls.jsonl` itself.

From the stop on, no new call is taken. A request that comes later, for example on a
connection that is still open, is not passed on. It gets status 503 with the code
`recorder_stopping`, or a closed connection if the recorder has ended. It is not counted.
A call that is running has 5 seconds to end.

If the recorder is killed, the first line stays `incomplete`. Do not use such a run.

- Before the stop there is only `calls.jsonl`.
- During the stop there can be files named `trace-1.unchecked`. They are drafts. The
  import check refuses them, because they are kept invalid on purpose.
- In the last moment of the stop the drafts become traces, one after the other. A kill
  then can leave some traces that import accepts. Each of them is whole and was checked,
  but others can be missing or refused.

The saved bodies are the text that was sent, with the same field order and the same
digits. Only line breaks between JSON values become spaces, because a trace has one
line per call.

Exit 0 means that every session gave a trace. Exit 2 means that at least one did not.

## Which calls are used

All calls are passed on, except `unreadable_request`, `host_not_allowed` and calls after the stop. A call goes into the trace only if it is a complete,
successful chat completion that was not streamed. The output counts the others by
reason. Except for `other_path` and `host_not_allowed`, one such call means no trace for
its session. The server may have seen that request, and it can have changed the cache.

| Reason | Meaning |
|---|---|
| `other_path` | Not a model call that makes text, for example the model list, a health check or embeddings |
| `other_model_call` | Another POST request, for example `/v1/completions` or `/v1/responses` |
| `streamed_call` | The reply was an event stream, or the request asked for one |
| `failed_call` | The status was not 200. A redirect is returned to the application, not followed |
| `retried_call` | The same request again after a failure, or the retry count of the OpenAI client was not 0 |
| `cut_by_server` | The server closed the connection too early |
| `cut_by_application` | The application closed the connection, or its sending side, before it had the reply. The recorder then ends the call to the server. A client must keep both sides open until the reply is there |
| `server_timeout` | The server was silent for longer than `--timeout` |
| `server_unreachable`, `tls_failed` | No connection, or the certificate was not accepted |
| `request_too_large`, `reply_too_large` | More than 8 MiB or 2 MiB |
| `request_compressed`, `reply_compressed` | The body has a content encoding such as gzip |
| `request_not_plain_json`, `reply_not_plain_json` | Not a UTF-8 JSON object, or a field appears twice |
| `invalid_session_name` | The name in `X-CacheCheck-Session` cannot be used, or the call has two different names |
| `unreadable_request` | Not a clear HTTP request, for example a header line that cannot be read. It is answered with status 400 and not passed on |
| `unreadable_reply` | The reply has a header line that cannot be read. The application gets status 502 instead |
| `host_not_allowed` | The request was sent to a host name that is not this machine. It is answered with status 403 and not passed on. See "Privacy" |
| `capture_full` | The recording reached 256 MiB |
| `unfinished_at_stop` | The recorder was stopped during the call |
| `recorder_error` | A fault in the recorder |

If there is no answer from the server, the recorder answers with status 502, with 504
after a timeout, or with 400 for `cut_by_application`. The body then names `llm-cachecheck record` and the reason.

Reasons for a whole session: `session_has_unusable_call`, `not_one_conversation`,
`fewer_than_two_calls`, `too_many_calls` (more than 128), `calls_overlap` (a call
started before the one before it ended), `output_exists` and `reply_in_two_sessions` (a
reply has the same `id`, the same `created` and the same answer as a reply in another
session, for example from the cache of a gateway; neither session gets a trace) and
`capture_changed` (another program changed `calls.jsonl` during the run). The answer means the
text, the thinking text, the tool calls and the finish reason. Replies of calls that are not
usable are compared too, but not streamed ones and not those packed in another way than gzip
or deflate. A session has the status
`mixed_routes` if its calls did not all have the same path and query. A gateway can send
them to different models, and a replay uses one address only. Other reasons come from the import check, with
the `position` of the request. Three are common. `unsupported_decoding` can mean that the
request has no `"temperature": 0`. `history_answer_changed` means that the application
did not send the last answer back as it was, for example without its thinking text.
`invalid_serving_identity` means that a reply named another model than the request. The
llama.cpp server names its model file unless you start it with `--alias NAME`. Then send
the same `NAME` in the request.
`no_chat_calls` means that nothing was recorded. A common
cause is an application that still uses the old base URL.

If the command cannot start, the reason is `invalid_arguments`, `duplicate_option`,
`invalid_upstream`, `output_exists`, `cannot_listen` or `file_error`.
`invalid_upstream` is also the reason if `--upstream` is the address of the recorder
itself. `file_error` and, for the whole run, `output_exists` can also come at the stop. The run is then incomplete.
`capture_write_failed` means that the disk was full or the file could not be written.
There is no trace then.

## Options

| Option | Meaning |
|---|---|
| `--upstream URL` | Base URL of the model server, `http` or `https` |
| `--out FOLDER` | New private folder |
| `--port N` | Port of the recorder, default 8900. 0 takes a free one |
| `--listen ADDRESS` | Default 127.0.0.1. With any other address, other machines may reach the recorder. It prints a warning |
| `--allow-host NAME` | Another host name that the application uses for the recorder, for example `host.docker.internal` from a container. Can be given more than once |
| `--timeout SECONDS` | Longest silence of the server, default 600. Making a connection has at most 30 |
| `--history transformed` | Passed to the import check. See REPLAY.md |

## Privacy

- The folder and its files can be read by their owner only, on POSIX. They hold every
  prompt and answer of the usable calls. Keep them private.
- No header is written to a file or shown, so no key is either. `Authorization` and
  other headers go to the server as they are. Paths are not written, since some
  servers take a key in the address.
- The terminal shows counts, reasons and file names, never content or session names.
- Certificates of an `https` server are checked. For your own certificate authority,
  set `SSL_CERT_FILE`. This worked with Python 3.12.13. The Python 3.9.6 that comes
  with macOS ignored it.
- Proxy settings from the environment are not used.
- A web page can point its own host name at 127.0.0.1 (DNS rebinding). Some model servers
  refuse such a name, but behind the recorder they only see their own address. So the
  recorder checks the name itself: `localhost`, loopback addresses and the names from
  `--allow-host` are accepted, others get status 403. With `--listen` set to an address
  that is not loopback, there is no such check.
- On loopback, a request without any `Host` header is accepted. Some simple HTTP/1.0
  programs send none. This does not reopen the check above: a browser always sends
  `Host`, and a web page can neither remove nor change it.

## What it changes for the server

The recorder adds a hop. The server gets the same method, path and body, with these
differences:

| Header | At the server |
|---|---|
| `Host` | The address of the server, not of the recorder |
| `Connection` | Always `close`. The recorder makes a new connection for every call |
| `Keep-Alive`, `Proxy-Connection`, `TE`, `Trailer`, `Upgrade`, and any header named in `Connection` | Removed. They belong to one connection |
| `X-CacheCheck-Session` | Removed |

All other headers arrive with the same names, values and order. If a header line cannot
be read, the call is not passed on, so no header is lost in silence. One case is known
where a header changes: a bare carriage return inside a value, which is not valid HTTP,
splits it into two headers. For the application,
the same connection headers of the reply are removed, and `Connection: close` is added
when the recorder closes the connection.

The chunks of a chunked body can have other sizes, and trailers after the last chunk are
dropped. Informational replies, such as status 103, are dropped too, and the application
gets the final one. A client that only speaks HTTP/1.0 gets a chunked reply without chunk marks.

The time of each call grows. On an Apple laptop with a stand-in server, the median over
100 calls rose from 0.3 ms to 0.7 ms for a short request, and from 1.3 ms to 6.4 ms for
one of 1 MB. If timing decides how your server groups requests, this can matter.

## What was run

One real run from end to end on 2026-12-21, made on the maintainer's side, on one Mac
with Apple Silicon (macOS). The server was the one of llama.cpp, build b10434, with context
4096 and one slot. The model was qwen2.5-coder 0.5b instruct Q4_K_M. The client used
only the standard library.

1. A made-up conversation of three turns went through the recorder, with temperature 0
   and 64 tokens. After Ctrl-C: exit 0, 3 calls recorded, one trace.
2. `replay.py import` wrote a plan from this trace, with `--target 2`, and
   `replay.py validate` accepted it. Nothing was edited by hand.
3. Four replay runs followed in the order of REPLAY.md, each on a newly started server.
   The two warm runs took 40 prompt tokens of the target from the cache, the two cold
   runs 0.
4. `replay.py compare` ended with exit 0 and `agreement`. The baseline was `matched`: the
   warm runs gave the recorded answers again. 40 of the 55 prompt tokens of the target were
   reused on the warm path.

The result is for this one short conversation, one small model and one server build.
This run had no tool calls, no streamed calls, no real application, no Ollama behind the
recorder and no `https`.

## What was tested with stand-in servers

On 2026-12-21, without a model:

- The clients openai 3.74.1, litellm 1.114.2 and `urllib`, on Python 3.12.13. Each had
  three plain turns and one tool call, with and without streaming. All 30 request bodies
  at the server were equal, byte for byte, to what the client sent. All 30 reply bodies
  were equal to what the server sent. The six sessions without streaming passed
  the import check. The calls are stored in `examples/recorder/`.
- With streaming, the server wrote for about 0.15 to 0.3 seconds. The first part reached
  the client after about 0.1 seconds at most.
- The OpenAI client against a stand-in that compresses: `reply_compressed` with its default
  settings, and a trace with `Accept-Encoding: identity`.
- `https` with a self-signed certificate, once trusted and once not.
- The tests ran on Python 3.9.6 and 3.12.13 on macOS. The tests for calls after the stop, for
  two routes in one session, for one reply in two sessions and for files that are already in
  the folder ran there on 2026-12-22.

Not tested: vLLM, Ollama, SGLang or any other model server than the one above, other
operating systems, HTTP/2, and WebSocket connections. HTTP/2 and WebSocket are not supported.

## What this cannot tell you

- Whether every call went through the recorder. A call sent straight to the server leaves
  no trace, and it can change the cache. Only your own run record gives the count.
- What else the server did at that time. Calls of other clients or other sessions can
  change the cache, and a replay sends one session alone.
- What happened before the recording. The server may already have had a warm cache.
- What a gateway behind the recorder changed or repeated.
- Whether two sessions with an equal `id`, but another `created` or another answer, got
  mixed up. Some servers give short numbers as ids, and these can be equal by chance.
- Whether a header, for example another key, sent a call to another model. Only the path and
  the query are compared.
- Why a call failed. The recording has the status and a reason, not the error text.
- Which model settings, template or weights the server used.
- Whether the cache changed an answer. Only the replay on your own server tests that.
