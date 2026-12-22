"""Send made-up conversations from real clients through the recorder and compare all bytes.

    python make_captures.py NEW_FILE    (needs openai and litellm)

The path of a call is: client, tap, recorder, stand-in server. The tap copies every
byte in both directions. NEW_FILE gets what the clients sent and received. No model,
no account. See README.md for the versions used.
"""

import atexit
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

from stand_in import StandIn, headers, read_message

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL, KEY = "made-up-model", "not-a-key"
TOOLS = [{"type": "function", "function": {
    "name": "lookup_order", "description": "Look up a made-up order.",
    "parameters": {"type": "object", "properties": {"order": {"type": "string"}},
                   "required": ["order"]}}}]


class Tap(socketserver.ThreadingTCPServer):
    """Copies bytes between the client and the recorder, and keeps them."""

    allow_reuse_address = daemon_threads = True

    def __init__(self, port):
        super().__init__(("127.0.0.1", 0), _Tap)
        self.port, self.connections = port, []
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()


class _Tap(socketserver.BaseRequestHandler):
    def handle(self):
        kept = [bytearray(), bytearray()]
        self.server.connections.append(kept)
        with socket.create_connection(("127.0.0.1", self.server.port)) as other:
            def copy(source, target, keep):
                try:
                    while True:
                        data = source.recv(65536)
                        if not data:
                            break
                        keep.extend(data)
                        target.sendall(data)
                    target.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
            up = threading.Thread(target=copy, args=(self.request, other, kept[0]), daemon=True)
            up.start()
            copy(other, self.request, kept[1])
            up.join(5)


def messages_of(raw, reply=False):
    """Split the bytes of one connection into HTTP messages."""
    raw = bytes(raw)
    if raw.endswith(b"data: [DONE]\n\n\r\n"):
        # The client closed the connection after the last event, before the end mark.
        raw += b"0\r\n\r\n"
    stream, result = io.BytesIO(raw), []
    while stream.tell() < len(raw):
        result.append(read_message(stream, "POST" if reply else None))
    return result


def openai_client(url, session, stream):
    from openai import OpenAI
    client = OpenAI(base_url=url, api_key=KEY, max_retries=0)

    def call(messages, **settings):
        kwargs = dict(model=MODEL, messages=messages, extra_headers=session, **settings)
        if stream:
            return joined(lambda: client.chat.completions.create(stream=True, **kwargs))
        return client.chat.completions.create(**kwargs).choices[0].message.model_dump(exclude_none=True)
    return call


def litellm_client(url, session, stream):
    import litellm

    def call(messages, **settings):
        kwargs = dict(model="openai/" + MODEL, api_base=url, api_key=KEY, max_retries=0,
                      num_retries=0, messages=messages, extra_headers=session, **settings)
        if stream:
            return joined(lambda: litellm.completion(stream=True, **kwargs))
        message = litellm.completion(**kwargs).choices[0].message
        result = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            result["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in message.tool_calls]
        return result
    return call


def urllib_client(url, session, stream):
    def call(messages, **settings):
        body = json.dumps(dict(model=MODEL, messages=messages, **settings,
                               **({"stream": True} if stream else {})), indent=2)
        request = urllib.request.Request(url + "/chat/completions", body.encode("ascii"), dict(
            session, **{"Content-Type": "application/json", "Authorization": "Bearer " + KEY}))
        with urllib.request.urlopen(request) as reply:
            if not stream:
                return json.loads(reply.read().decode("utf-8"))["choices"][0]["message"]
            text = reply.read().decode("utf-8")
        parts = [json.loads(line[6:]) for line in text.split("\n\n") if line and "[DONE]" not in line]
        deltas = [p["choices"][0]["delta"] for p in parts]
        return dict({"role": "assistant", "content": "".join(d.get("content") or "" for d in deltas)},
                    **{"tool_calls": [{k: v for k, v in c.items() if k != "index"} for c in d["tool_calls"]]
                       for d in deltas if d.get("tool_calls")})
    return call


FIRST = []      # seconds from the call to the first and to the last part of a stream


def joined(start_stream):
    start, times, text, calls = time.monotonic(), [], "", []
    for part in start_stream():
        times.append(time.monotonic() - start)
        delta = part.choices[0].delta
        text += delta.content or ""
        for c in delta.tool_calls or []:
            calls.append({"id": c.id, "type": "function", "function": {
                "name": c.function.name, "arguments": c.function.arguments}})
    FIRST.append((times[0], times[-1]))
    return dict({"role": "assistant", "content": text or None}, **({"tool_calls": calls} if calls else {}))


def plain(call):
    messages = [{"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": "Which season follows winter? \u2744"}]
    for question in ("And the next one?", "And after that?", None):
        reply = call(messages, temperature=0, max_tokens=32, seed=7)
        messages = messages + [{"role": "assistant", "content": reply["content"]},
                               {"role": "user", "content": question}]


def tool(call):
    settings = dict(temperature=0, max_tokens=64, tools=TOOLS, tool_choice="auto")
    messages = [{"role": "user", "content": "Where is order A12?"}]
    reply = call(messages, **settings)
    messages = messages + [reply, {"role": "tool", "content": "Shipped",
                                   "tool_call_id": reply["tool_calls"][0]["id"]}]
    call(messages, **settings)


def main():
    os.environ.update(LITELLM_LOCAL_MODEL_COST_MAP="True")
    out = open(sys.argv[1], "x", encoding="utf-8")
    server, rows, differences = StandIn(pause=0.15), [], set()
    with tempfile.TemporaryDirectory() as folder:
        recording = Path(folder) / "recording"
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "record.py"), "--upstream", server.url + "/v1",
             "--port", "0", "--out", str(recording)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        atexit.register(process.kill)       # also if a comparison fails
        port = int(process.stderr.readline().split(":")[-1].split("/")[0])
        for name, make in (("openai", openai_client), ("litellm", litellm_client),
                           ("urllib", urllib_client)):
            package = name + " " + (platform.python_version() if name == "urllib" else version(name))
            for stream in (False, True):
                for conversation in (plain, tool):
                    label = "-".join([name, conversation.__name__] + ["stream"] * stream)
                    tap, seen = Tap(port), len(server.received)
                    conversation(make("http://127.0.0.1:%d/v1" % tap.server_address[1],
                                      {"X-CacheCheck-Session": label}, stream))
                    time.sleep(0.3)
                    sent = [m for c in tap.connections for m in messages_of(c[0])]
                    got = [m for c in tap.connections for m in messages_of(c[1], True)]
                    assert len(sent) == len(got) == len(server.received) - seen
                    for i, (request, reply) in enumerate(zip(sent, got), seen):
                        head, body = server.received[i]
                        assert body == request[1] and body, "request bytes differ"
                        answered = messages_of(server.sent[i], True)[0]
                        assert answered[1] == reply[1] and reply[1], "reply bytes differ"
                        assert request[0].split(b"\r\n")[0] == head.split(b"\r\n")[0]
                        assert answered[0].split(b"\r\n")[0] == reply[0].split(b"\r\n")[0]
                        for side, a, b in (("request", request[0], head), ("reply", answered[0], reply[0])):
                            a, b = headers(a), headers(b)
                            differences.update((side, "before", n, v if n != "Host" else "...") for n, v in a if (n, v) not in b)
                            differences.update((side, "after", n, v if n != "Host" else "...") for n, v in b if (n, v) not in a)
                        rows.append(dict(client=package, session=label,
                                         request=request[2].decode("utf-8"),
                                         reply=reply[2].decode("utf-8")))
                    tap.shutdown()
        process.terminate()
        print(process.communicate(timeout=20)[0])
    for row in rows:
        out.write(json.dumps(row) + "\n")
    out.close()
    print(len(rows), "calls: bodies, request lines and status lines are equal in both directions")
    for item in sorted(differences):
        if item[2].lower() != "x-cachecheck-session":
            print("header", *item)
    for first, last in FIRST:
        print("stream: first part after %.3f s, last part after %.3f s" % (first, last))


if __name__ == "__main__":
    main()
