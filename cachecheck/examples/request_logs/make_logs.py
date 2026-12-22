"""Make the logs in this folder again. Content is made up. No model, no account.

    python make_logs.py litellm NEW_FOLDER    (needs litellm and tenacity)
    python make_logs.py otel NEW_FOLDER       (needs openai, opentelemetry-sdk and
                                               opentelemetry-instrumentation-genai-openai)

A small server on 127.0.0.1 gives fixed replies and records each request body
as it arrived. See README.md for the versions used.
"""

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time

TOOLS = [{"type": "function", "function": {
    "name": "lookup_order", "description": "Look up a made-up order.",
    "parameters": {"type": "object", "properties": {"order": {"type": "string"}},
                   "required": ["order"]}}}]
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.bodies, self.fail, self.replies, self.answers, self.shape = [], 0, 0, [], None
        self.url = "http://127.0.0.1:%d/v1" % self.server_address[1]
        threading.Thread(target=self.serve_forever, daemon=True).start()


def shaped(answer, shape):
    """The fields a real server adds, copied from its source code. The values are made up.

    vllm: ChatCompletionResponse in vLLM 0.35.0. llamacpp: to_json_oaicompat_chat in
    llama.cpp v1.2.0. No real vLLM or llama.cpp was run.
    """
    choice, usage = answer["choices"][0], answer["usage"]
    message, prompt = choice["message"], usage["prompt_tokens"]
    if shape == "vllm":
        choice["message"] = {"role": "assistant", "content": message["content"], "refusal": None,
                             "audio": None, "function_call": None, "reasoning": None}
        if "tool_calls" in message:
            choice["message"]["tool_calls"] = message["tool_calls"]
        choice.update(stop_reason=None, token_ids=None, routed_experts=None, weight_versions=None)
        del usage["prompt_tokens_details"]
        usage["completion_tokens_details"] = None
        answer.update(dict.fromkeys(("service_tier", "prompt_logprobs", "prompt_token_ids",
                                     "prompt_text", "kv_transfer_params", "ec_transfer_params",
                                     "metrics")))
    elif shape == "llamacpp":
        message["content"] = message["content"] or ""
        del choice["logprobs"]
        answer["timings"] = {
            "cache_n": 0, "prompt_n": prompt, "prompt_ms": 5.0, "prompt_per_token_ms": 0.25,
            "prompt_per_second": 4000.0, "predicted_n": 6, "predicted_ms": 3.0,
            "predicted_per_token_ms": 0.5, "predicted_per_second": 2000.0}
    return answer


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        server = self.server
        raw = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
        server.bodies.append(raw)
        body = json.loads(raw)
        if server.fail:
            server.fail -= 1
            return self.reply(500, {"error": {"message": "made-up failure"}})
        if "messages" not in body:
            return self.reply(200, {"object": "list", "model": body["model"], "data": [
                {"object": "embedding", "index": 0, "embedding": [0.5]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1}})
        server.replies += 1
        name, last = "chatcmpl-made-up-%d" % server.replies, body["messages"][-1]
        message, finish = {"role": "assistant",
                           "content": "Made-up reply %d. \u00c9t\u00e9." % len(body["messages"])}, "stop"
        if body.get("tools") and last["role"] == "user" and "order" in last["content"]:
            message, finish = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_%d" % server.replies, "type": "function",
                 "function": {"name": "lookup_order",
                              "arguments": '{"order":  "A12"}'}}]}, "tool_calls"
        if body.get("stream"):
            chunk = {"id": name, "object": "chat.completion.chunk", "created": 1,
                     "model": body["model"]}
            parts = [({"role": "assistant", "content": "Made-up reply."}, None), ({}, "stop")]
            text = "".join("data: %s\n\n" % json.dumps(dict(chunk, choices=[
                {"index": 0, "delta": delta, "finish_reason": why}])) for delta, why in parts)
            return self.reply(200, text + "data: [DONE]\n\n", "text/event-stream")
        prompt = 10 * len(body["messages"])
        answer = shaped({
            "id": name, "object": "chat.completion", "created": 1, "model": body["model"],
            "system_fingerprint": "made-up",
            "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": 6, "total_tokens": prompt + 6,
                      "prompt_tokens_details": {"cached_tokens": 0}}}, server.shape)
        server.answers.append(json.dumps(answer))
        self.reply(200, answer)

    def reply(self, status, data, kind="application/json"):
        raw = (data if isinstance(data, str) else json.dumps(data)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def plain_session(call):
    """Three turns. call(messages, **settings) returns the assistant message."""
    messages = [{"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": "Which season follows winter? \u2744"}]
    for question in ("And the next one?", "And after that?", None):
        answer = call(messages, temperature=0, max_tokens=32, seed=7, extra_body=NO_THINKING)
        messages = messages + [{"role": "assistant", "content": answer.content},
                               {"role": "user", "content": question}]


def as_dict(message):
    """Only the parts of an answer that the next request needs."""
    result = {"role": "assistant", "content": message.content}
    if message.tool_calls:
        result["tool_calls"] = [
            {"id": c.id, "type": "function",
             "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in message.tool_calls]
    return result


def tool_session(call, append=lambda message: message):
    """A tool call, its result, and one more question."""
    settings = dict(temperature=0, max_completion_tokens=64, tools=TOOLS, tool_choice="auto",
                    parallel_tool_calls=False)
    messages = [{"role": "user", "content": "Where is order A12?"}]
    asked = call(messages, **settings)
    # Many applications append the returned object itself.
    messages = messages + [append(asked), {"role": "tool", "tool_call_id": asked.tool_calls[0].id,
                                   "content": "Shipped"}]
    answer = call(messages, **settings)
    call(messages + [{"role": "assistant", "content": answer.content},
                     {"role": "user", "content": "Thank you. Is it late?"}], **settings)


def make_litellm(folder):
    os.environ.update(LITELLM_LOCAL_MODEL_COST_MAP="True", HF_HUB_OFFLINE="1")
    import litellm
    from litellm_logger import FIELDS, RequestLog

    class Log(RequestLog):
        def write(self, kwargs):
            self.payload = kwargs["standard_logging_object"]
            super().write(kwargs)

    server = Server()
    target = {"api_base": server.url, "api_key": "not-a-key"}

    logger = Log(folder / "litellm_calls.jsonl")
    litellm.callbacks = [logger]

    def log_to(name):
        # LiteLLM keeps callbacks that were set before, so use one and move it.
        logger.out.close()
        logger.out = RequestLog(folder / name).out

    def wait(name, rows):
        # LiteLLM logs from another thread.
        end = time.monotonic() + 20
        while not (folder / name).exists() or len((folder / name).read_text().splitlines()) < rows:
            if time.monotonic() > end:
                raise SystemExit("no log row for a call")
            time.sleep(0.02)

    rows = 0
    for shape in (None, "vllm", "llamacpp"):
        server.shape = shape
        for prefix, label in ((p, k) for p in ("openai", "hosted_vllm") for k in ("plain", "tool")):
            def call(messages, **settings):
                nonlocal rows
                reply = litellm.completion(
                    model=prefix + "/made-up-model", messages=messages, max_retries=0,
                    litellm_session_id="-".join(filter(None, (prefix, shape, label))), **target, **settings)
                rows += 1
                wait("litellm_calls.jsonl", rows)
                return reply.choices[0].message
            if label == "plain":
                plain_session(call)
            elif shape is None:
                tool_session(call)
            else:
                # The LiteLLM object would send provider_specific_fields. See "appended-object".
                tool_session(call, as_dict)
    server.shape = None
    # The body exactly as it arrived and the answer as it was sent, in the same order.
    (folder / "litellm_answers.jsonl").write_text("\n".join(server.answers) + "\n",
                                                  encoding="utf-8")
    (folder / "litellm_sent.jsonl").write_text("\n".join(server.bodies) + "\n", encoding="utf-8")

    # Calls that must be refused. Each has its own session id.
    name = "litellm_refused.jsonl"
    log_to(name)
    chat = dict(target, model="openai/made-up-model", temperature=0, max_tokens=32, max_retries=0,
                messages=[{"role": "user", "content": "PRIVATE question"}])
    list(litellm.completion(stream=True, litellm_session_id="streamed", **chat))
    wait(name, 1)
    server.fail = 1
    try:
        litellm.completion(litellm_session_id="failed", **chat)
    except litellm.InternalServerError:
        wait(name, 2)
    litellm.cache = litellm.Cache(type="local")
    litellm.completion(caching=True, litellm_session_id="fills-cache", **chat)
    wait(name, 3)
    time.sleep(0.5)
    litellm.completion(caching=True, litellm_session_id="cached", **chat)
    wait(name, 4)
    litellm.cache = None
    litellm.embedding(model="openai/made-up-model", input=["PRIVATE text"], max_retries=0,
                      litellm_session_id="embedding", **target)
    wait(name, 5)
    litellm.turn_off_message_logging = True
    litellm.completion(litellm_session_id="redacted", **chat)
    wait(name, 6)
    litellm.turn_off_message_logging = False
    router = litellm.Router(num_retries=1, retry_after=0, model_list=[
        {"model_name": "alias", "litellm_params": dict(target, model="openai/made-up-model")}])
    server.fail = 1
    router.completion(model="alias", temperature=0, max_tokens=32, messages=chat["messages"],
                      litellm_session_id="retried")
    wait(name, 8)

    async def one_async_call():
        await litellm.acompletion(litellm_session_id="async", **chat)
        while len((folder / name).read_text().splitlines()) < 9:
            await asyncio.sleep(0.02)
    asyncio.run(asyncio.wait_for(one_async_call(), 20))

    # LiteLLM's own retry. The server gets the last request twice.
    litellm.completion(litellm_session_id="num-retries", **dict(chat, model="hosted_vllm/m"))
    wait(name, 10)
    server.fail = 1
    server.bodies.clear()
    litellm.completion(litellm_session_id="num-retries", num_retries=1,
                       **dict(chat, model="hosted_vllm/m"))
    wait(name, 11)
    assert len(server.bodies) == 2
    # An application that appends LiteLLM's answer object to its messages.
    server.shape = "vllm"
    vllm = dict(chat, model="hosted_vllm/m", litellm_session_id="appended-object")
    first = litellm.completion(**vllm).choices[0].message
    wait(name, 12)
    litellm.completion(**dict(vllm, messages=chat["messages"] + [
        first, {"role": "user", "content": "PRIVATE next"}]))
    wait(name, 13)
    assert "provider_specific_fields" in server.bodies[-1]
    server.shape = None

    # The standard payload without the sent body, next to what was really sent.
    server.bodies.clear()
    strict = [{"type": "function", "function": dict(TOOLS[0]["function"], strict=True)}]
    keep = FIELDS + ("model", "messages", "model_parameters")
    with open(folder / "litellm_payload.jsonl", "x", encoding="utf-8") as out:
        for row, settings in enumerate((dict(extra_body=NO_THINKING), dict(user="made-up-user"),
                                        dict(tools=strict, model="hosted_vllm/made-up-model")), 14):
            litellm.completion(litellm_session_id="payload-only", **dict(chat, **settings))
            wait(name, row)
            out.write(json.dumps({k: logger.payload[k] for k in keep}) + "\n")
    (folder / "litellm_payload_sent.jsonl").write_text(
        "\n".join(server.bodies) + "\n", encoding="utf-8")
    # Those calls were also added to the last log. Keep only its own 13 rows.
    rows = (folder / name).read_text(encoding="utf-8").splitlines()[:13]
    (folder / name).write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_otel(folder):
    from openai import OpenAI
    from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
    from opentelemetry.util.genai.types import ContentCapturingMode
    server = Server()
    client = OpenAI(base_url=server.url, api_key="not-a-key", max_retries=0)

    def record(name, mode, use):
        server.bodies.clear()
        with open(folder / (name + "_spans.jsonl"), "x", encoding="utf-8") as out:
            provider = TracerProvider()
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(
                out=out, formatter=lambda span: span.to_json(indent=None) + "\n")))
            instrumentor = OpenAIInstrumentor()
            instrumentor.instrument(tracer_provider=provider, content_capturing_mode=mode)
            use(lambda messages, **settings: client.chat.completions.create(
                model="made-up-model", messages=messages, **settings).choices[0].message)
            instrumentor.uninstrument()
        (folder / (name + "_sent.jsonl")).write_text(
            "\n".join(server.bodies) + "\n", encoding="utf-8")

    def sessions(call):
        plain_session(call)
        tool_session(call)

    def pairs(call):
        """Two different requests each time. Compare their spans."""
        ask = [{"role": "user", "content": "Hello"}]
        base = dict(temperature=0, max_tokens=32)
        call(ask, **base)
        call(ask, temperature=0, max_completion_tokens=32)
        call(ask, **base)
        call(ask, extra_body=NO_THINKING, **base)
        call(ask, tools=TOOLS, **base)
        call(ask, tools=TOOLS, tool_choice="none", parallel_tool_calls=False, **base)
        strict = [{"type": "function", "function": dict(TOOLS[0]["function"], strict=True)}]
        call(ask, tools=TOOLS, **base)
        call(ask, tools=strict, **base)
        for arguments in ('{"order":  "A12"}', '{"order":"A12"}'):
            call(ask + [{"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "lookup_order", "arguments": arguments}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "Shipped"}],
                tools=TOOLS, **base)

    record("otel", ContentCapturingMode.SPAN_ONLY, sessions)
    record("otel_pairs", ContentCapturingMode.SPAN_ONLY, pairs)
    record("otel_default", None, sessions)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("litellm", "otel"):
        raise SystemExit(__doc__)
    destination = Path(sys.argv[2])
    destination.mkdir()
    {"litellm": make_litellm, "otel": make_otel}[sys.argv[1]](destination)
