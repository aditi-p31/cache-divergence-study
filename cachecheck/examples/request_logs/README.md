# Request logs used by the converter tests

Real logs with made-up content, made on 2026-12-21 with `make_logs.py`. A small
server on 127.0.0.1 gave fixed replies and wrote down every request body it
received. No model and no account were used. See [CONVERT.md](../../CONVERT.md).

| File | What it holds |
|---|---|
| `litellm_logger.py` | The LiteLLM callback that wrote the logs |
| `litellm_calls.jsonl` | Twelve sessions of three calls: one plain and one with a tool call, for the providers `openai` and `hosted_vllm`, each with three shapes of reply |
| `litellm_sent.jsonl`, `litellm_answers.jsonl` | The 36 bodies the server received and the 36 answers it sent, in the same order |
| `litellm_refused.jsonl` | Streamed, failed, cached, embedding, redacted and retried calls, a session that appended LiteLLM's answer object, and two ordinary single calls |
| `litellm_payload.jsonl` | Parts of LiteLLM's standard payload for three calls, without the sent body |
| `litellm_payload_sent.jsonl` | The three bodies the server received for them |
| `otel_spans.jsonl`, `otel_sent.jsonl` | OpenTelemetry spans of a plain and a tool session with content capture on, and the bodies |
| `otel_default_spans.jsonl`, `otel_default_sent.jsonl` | The same calls with the default setting, which captures no content |
| `otel_pairs_spans.jsonl`, `otel_pairs_sent.jsonl` | Five pairs of different requests whose spans are the same |

The three shapes are a minimal reply, a reply with the fields of vLLM 0.35.0, and
a reply with the fields of llama.cpp v1.2.0. The field names were copied from the
source code of those versions. Neither server was run.

The callback got the field `server` after these logs were made, so they do not have it.

Versions, all on Python 3.12.13:

- LiteLLM files: litellm 1.114.2, openai 3.74.1, tenacity 9.2.1. LiteLLM needs
  tenacity for `num_retries`.
- OpenTelemetry files: opentelemetry-instrumentation-genai-openai 1.4b0,
  opentelemetry-util-genai 1.4b0, opentelemetry-sdk 1.46.2, openai 3.74.1.
