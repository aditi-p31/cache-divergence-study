"""A stand-in model server that keeps the exact bytes it received and sent.

Used by test_record.py and make_captures.py. It runs no model. Standard library only.
To try the recorder without a model server: python3 stand_in.py 8080
"""

import json
import re
import socketserver
import sys
import threading
import time


def read_message(stream, reply_to=None):
    """Read one HTTP message. Return its head, its body and all bytes as they arrived.

    For a reply give the request method in reply_to. The body of a chunked message
    is returned without the chunk marks. A message that was cut raises EOFError.
    """
    head = b""
    while not head.endswith(b"\r\n\r\n"):
        line = stream.readline()
        if not line:
            raise EOFError("cut in the head")
        head += line
    raw, body = head, b""
    length = re.search(rb"\r\nContent-Length: *([0-9]+)", head, re.I)
    if reply_to == "HEAD":
        return head, body, raw
    if re.search(rb"\r\nTransfer-Encoding: *chunked", head, re.I):
        while True:
            line = stream.readline()
            if not line:
                raise EOFError("cut between chunks")
            data = stream.read(int(line, 16) + 2)
            raw += line + data
            if not int(line, 16):
                return head, body, raw
            if len(data) != int(line, 16) + 2:
                raise EOFError("cut in a chunk")
            body += data[:-2]
    if length:
        body = stream.read(int(length.group(1)))
        if len(body) != int(length.group(1)):
            raise EOFError("cut in the body")
    elif reply_to:
        body = stream.read()
    return head, body, raw + body


def headers(head):
    """The header lines of a message as (name, value) pairs, in order."""
    lines = head.decode("latin-1").split("\r\n")[1:-2]
    return [(n, v.strip()) for n, _, v in (line.partition(":") for line in lines)]


def http(body=b"", status="200 OK", kind="application/json", *extra):
    lines = ["HTTP/1.1 " + status, "Server: stand-in", "Content-Type: " + kind,
             "Content-Length: %d" % len(body)] + list(extra)
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body


def answer(number, body):
    """A made-up chat completion, written with unusual spaces and numbers on purpose."""
    last, message, finish = body["messages"][-1], {}, "stop"
    message = {"role": "assistant", "content": "Made-up reply %d. \u00c9t\u00e9." % len(body["messages"])}
    if body.get("tools") and last["role"] == "user" and "order" in last["content"]:
        finish = "tool_calls"
        message = {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_%d" % number, "type": "function",
             "function": {"name": "lookup_order", "arguments": '{"order":  "A12"}'}}]}
    prompt = 10 * len(body["messages"])
    return json.dumps({
        "id": "chatcmpl-made-up-%d" % number, "object": "chat.completion", "created": 1,
        "model": body["model"], "choices": [
            {"index": 0, "message": message, "logprobs": None, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": 6, "total_tokens": prompt + 6}},
        ensure_ascii=False, indent=1).encode("utf-8")


def events(number, body, pause):
    """The same kind of answer as an event stream, one chunk at a time."""
    base = {"id": "chatcmpl-made-up-%d" % number, "object": "chat.completion.chunk",
            "created": 1, "model": body["model"]}
    message = json.loads(answer(number, body).decode("utf-8"))["choices"][0]["message"]
    if message.get("tool_calls"):
        parts = [{"role": "assistant", "tool_calls": [dict(message["tool_calls"][0], index=0)]}]
    else:
        parts = [{"role": "assistant", "content": message["content"][:7]},
                 {"content": message["content"][7:]}]
    finish = "tool_calls" if message.get("tool_calls") else "stop"
    yield (b"HTTP/1.1 200 OK\r\nServer: stand-in\r\nContent-Type: text/event-stream\r\n"
           b"Transfer-Encoding: chunked\r\n\r\n")
    for delta, why in [(d, None) for d in parts] + [({}, finish), (None, None)]:
        text = "[DONE]" if delta is None else json.dumps(dict(base, choices=[
            {"index": 0, "delta": delta, "finish_reason": why}]))
        data = ("data: %s\n\n" % text).encode("utf-8")
        yield b"%x\r\n%s\r\n" % (len(data), data)
        yield pause if delta is not None else 0
    yield b"0\r\n\r\n"


class StandIn(socketserver.ThreadingTCPServer):
    """Set `script` to a function of (number, head, body) to answer in another way.

    It returns a list or generator of steps: bytes are sent, a number is a pause in
    seconds, "wait" waits until the other side hangs up, None ends the connection at once.
    """

    allow_reuse_address = daemon_threads = True
    request_queue_size = 128

    def __init__(self, script=None, pause=0.0, port=0):
        super().__init__(("127.0.0.1", port), _Connection)
        self.script, self.pause = script or self.default, pause
        self.received, self.sent, self.lock = [], [], threading.Lock()
        self.hung_up = threading.Event()
        self.url = "http://127.0.0.1:%d" % self.server_address[1]
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()

    def handle_error(self, request, client_address):
        pass

    def default(self, number, head, body):
        if not head.startswith(b"POST") or b"/chat/completions" not in head.split(b"\r\n")[0]:
            return [http(b'{"object": "list", "data": []}')]
        body = json.loads(body.decode("utf-8"))
        return events(number, body, self.pause) if body.get("stream") else [http(answer(number, body))]


class _Connection(socketserver.StreamRequestHandler):
    disable_nagle_algorithm = True

    def handle(self):
        server = self.server
        try:
            head, body, _ = read_message(self.rfile)
        except (EOFError, OSError):
            server.hung_up.set()
            return
        with server.lock:
            server.received.append((head, body))
            number = len(server.received)
            server.sent.append(b"")
        for step in server.script(number, head, body):
            if step is None:
                return
            if step == "wait":
                try:
                    self.rfile.read(1)
                except OSError:
                    pass
                server.hung_up.set()
            elif isinstance(step, bytes):
                try:
                    self.wfile.write(step)
                except OSError:
                    server.hung_up.set()
                    return
                server.sent[number - 1] += step
            elif step:
                time.sleep(step)


if __name__ == "__main__":
    print("Stand-in server on", StandIn(port=int(sys.argv[1])).url, "- no model, made-up replies")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
