"""Tests for the recorder, with a stand-in server and stored calls of real clients.

examples/recorder/README.md says how the stored calls were made. No model is used.
"""

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import gzip
import io
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import ssl
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch
import zlib
from urllib.parse import urlsplit

import record
import replay

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "examples" / "recorder"))
try:
    from stand_in import StandIn, answer, events, headers, http, read_message
finally:
    sys.path.pop(0)

SECRET = "PRIVATE-TOKEN-1"


def post(body, *extra, path="/v1/chat/completions"):
    lines = ["POST %s HTTP/1.1" % path, "Host: localhost", "Content-Type: application/json",
             "Content-Length: %d" % len(body)] + list(extra)
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body


def turn(number, name="PRIVATE", **extra):
    """Request `number` of a made-up conversation, as answered by the stand-in."""
    messages = [{"role": "user", "content": name + " 1"}]
    for i in range(2, number + 1):
        messages += [{"role": "assistant", "content": "Made-up reply %d. \u00c9t\u00e9." % len(messages)},
                     {"role": "user", "content": "%s %d" % (name, i)}]
    return json.dumps(dict(model="m", messages=messages, temperature=0, max_tokens=9, **extra)).encode("utf-8")


class Case(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "recording"
        self.recorder = None

    def stand_in(self, *args, **kwargs):
        server = StandIn(*args, **kwargs)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def record(self, script=None, url=None, **options):
        self.server = self.stand_in(script)
        self.recorder = record.Recorder(("127.0.0.1", 0), urlsplit(url or self.server.url),
                                        self.out, **options)
        self.addCleanup(self.recorder.capture.close)
        self.addCleanup(self.recorder.server_close)
        self.port = self.recorder.server_address[1]
        threading.Thread(target=self.recorder.serve_forever, args=(0.02,), daemon=True).start()

    def connect(self):
        client = socket.create_connection(("127.0.0.1", self.port), 20)
        self.addCleanup(client.close)
        return client

    def send(self, raw):
        """Send raw bytes and return the head and body of the reply."""
        with self.connect() as client:
            client.sendall(raw)
            with client.makefile("rb") as stream:
                head, body, _ = read_message(stream, raw.split(b" ")[0].decode())
        return head, body

    def finish(self):
        self.recorder.shutdown()
        self.recorder.server_close()
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            result = self.recorder.finish()
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn("PRIVATE", json.dumps(result))
        return result

    def wait_for_rows(self, active=0):
        """The row of a call follows its reply, so an application can be ahead of it."""
        with self.recorder.lock:
            self.assertTrue(self.recorder.lock.wait_for(lambda: self.recorder.active == active, 20))

    def rows(self):
        lines = (self.out / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def refused(self, reason, session="session_has_unusable_call", **counts):
        """The run has this one unusable call, and there is no trace."""
        result = self.finish()
        self.assertEqual(result["counts"], dict({reason: 1}, **counts))
        self.assertEqual([s.get("reason") for s in result["sessions"]], [session])
        self.assertEqual((result["status"], result["exit_code"]), ("refused", 2))
        self.assertEqual(os.listdir(str(self.out)), ["calls.jsonl"])
        rows = [r for r in self.rows()[1:] if r["reason"] == reason]
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0]), {"call", "session", "usable", "reason", "status"})
        self.assertFalse(rows[0]["usable"])
        return result

    def imported(self, path, expected):
        out = io.StringIO()
        with redirect_stdout(out):
            code = replay.main(["import", str(path), "--expected", str(expected), "--target", "2"])
        report = json.loads(out.getvalue())
        self.assertEqual(code, report["exit_code"])
        return report


class Passing(Case):
    def test_stored_calls_of_real_clients_pass_unchanged(self):
        stored = [json.loads(line) for line in (HERE / "examples" / "recorder" / "captures.jsonl")
                  .read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(stored), 30)
        self.record(lambda number, head, body: [stored[number - 1]["reply"].encode("utf-8")])
        for i, row in enumerate(stored):
            with self.subTest(call=i, client=row["client"]):
                raw = row["request"].encode("utf-8")
                reply_head, reply_body = self.send(raw)
                sent_head, sent_body, _ = read_message(io.BytesIO(raw))
                head, body = self.server.received[i]
                self.assertEqual(body, sent_body)
                self.assertEqual(head.split(b"\r\n")[0], sent_head.split(b"\r\n")[0])
                server_head, server_body, _ = read_message(
                    io.BytesIO(row["reply"].encode("utf-8")), "POST")
                self.assertEqual(reply_body, server_body)
                own = ("connection",)
                self.assertEqual([h for h in headers(reply_head) if h[0].lower() not in own],
                                 [h for h in headers(server_head) if h[0].lower() not in own])
        result = self.finish()
        self.assertEqual(result["counts"], {"recorded": 15, "streamed_call": 15})
        names = list(dict.fromkeys(row["session"] for row in stored))
        for name, session in zip(names, result["sessions"]):
            if name.endswith("stream"):
                self.assertEqual(session["reason"], "session_has_unusable_call")
                continue
            path = self.out / session["file"]
            report = self.imported(path, session["calls"])
            self.assertEqual((report["status"], report["history_status"]), ("valid_trace", "append_only"))
            bodies = [r["request"].encode("utf-8").partition(b"\r\n\r\n")[2]
                      for r in stored if r["session"] == name]
            for line, body in zip(path.read_bytes().splitlines(), bodies):
                self.assertEqual(json.loads(line.decode("utf-8"))["session_id"], name)
                self.assertIn(b'"request":' + body.replace(b"\n", b" ") + b',"response":', line)

    def test_only_the_documented_headers_change(self):
        self.record(lambda *_: [http(b"{}", "200 Fine", "application/json", "Connection: close",
                                     "Keep-Alive: timeout=5", "X-Two: a", "X-Two: b")])
        body = turn(1)
        raw = post(body, "Authorization: Bearer " + SECRET, "x-MiXeD:  \u00e9 two  spaces", "X-Two: a",
                   "X-Two: b", "Connection: keep-alive, X-Hop", "X-Hop: 1", "Keep-Alive: 5", "TE: trailers",
                   "Proxy-Connection: x", "Upgrade: h2c", "X-CacheCheck-Session: one", "Accept-Encoding: gzip")
        reply_head, _ = self.send(raw)
        host = self.server.url[len("http://"):]
        self.assertEqual(headers(self.server.received[0][0]), [
            ("Host", host), ("Content-Type", "application/json"), ("Content-Length", str(len(body))),
            ("Authorization", "Bearer " + SECRET), ("x-MiXeD", "\u00e9 two  spaces"),
            ("X-Two", "a"), ("X-Two", "b"), ("Connection", "close"), ("Accept-Encoding", "gzip")])
        self.assertTrue(reply_head.startswith(b"HTTP/1.1 200 Fine\r\n"))
        self.assertEqual(headers(reply_head), [
            ("Server", "stand-in"), ("Content-Type", "application/json"), ("Content-Length", "2"),
            ("X-Two", "a"), ("X-Two", "b")])

    def test_unusual_json_text_is_saved_as_sent(self):
        first = (b'{ "top_p" : 1.000,\r\n\t"temperature":0.0, "max_tokens":9,"model":"m",\n'
                 b'"messages":[{"content":"PRIVATE \\u00e9 \\n \xc3\xa9","role":"user"}]}')
        second = first[:-2] + (',{"role":"assistant","content":"Made-up reply 1. \u00c9t\u00e9."},'
                               '{"role":"user","content":"b"}]}').encode("utf-8")
        self.record()
        for body in (first, second):
            self.send(post(body))
        self.assertEqual([b for _, b in self.server.received], [first, second])
        self.assertEqual(self.finish()["counts"], {"recorded": 2})
        trace = (self.out / "trace-1.jsonl").read_bytes()
        for number, body in enumerate((first, second)):
            self.assertIn(body.replace(b"\r", b" ").replace(b"\n", b" "), trace)
            self.assertIn(self.server.sent[number].partition(b"\r\n\r\n")[2].replace(b"\n", b" "), trace)
        self.assertEqual(self.imported(self.out / "trace-1.jsonl", 2)["status"], "valid_trace")

    def test_number_that_would_change_is_left_to_the_import_check(self):
        self.record()
        for number in (1, 2):
            self.send(post(turn(number)[:-1] + b',"seed":7,"top_p":1.00000000000000000001}'))
        session, = self.finish()["sessions"]
        self.assertEqual((session["reason"], session["position"]), ("request_number_precision_loss", 1))

    def test_chunked_request_on_a_kept_connection(self):
        self.record()
        with self.connect() as client, client.makefile("rb") as stream:
            for number in (1, 2):
                body = turn(number)
                client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                               b"Transfer-Encoding: chunked\r\n\r\n")
                for i in range(0, len(body), 50):
                    client.sendall(b"%X;x=y\r\n%s\r\n" % (len(body[i:i + 50]), body[i:i + 50]))
                client.sendall(b"0\r\n\r\n")
                read_message(stream, "POST")
                self.assertEqual(self.server.received[-1][1], body)
        self.assertEqual(self.finish()["status"], "recorded")

    def test_stream_arrives_while_the_server_still_writes(self):
        more = threading.Event()

        def script(number, head, body):
            steps = list(events(number, json.loads(body.decode("utf-8")), 0))
            yield b"".join(s for s in steps[:2] if s)
            more.wait(20)       # goes on only after the client has the first event
            for step in steps[2:]:
                yield step
        self.record(script)
        with self.connect() as client, client.makefile("rb") as stream:
            client.sendall(post(turn(1, stream=True)))
            while not stream.readline().startswith(b"data: "):
                pass
            self.assertFalse(more.is_set())
            more.set()
            rest = stream.read1(1 << 20)
            while not rest.endswith(b"0\r\n\r\n"):
                rest += stream.read1(1 << 20)
        self.assertIn(b"[DONE]", rest)
        self.refused("streamed_call")

    def test_informational_replies_are_skipped(self):
        self.record(lambda number, head, body: [
            b"HTTP/1.1 103 Early Hints\r\nLink: </x>\r\n\r\nHTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 102 Wait\r\n\r\n",
            0.05 * number, http(answer(number, json.loads(body.decode("utf-8"))))])
        for number in (1, 2):
            head, body = self.send(post(turn(number)))
            self.assertTrue(head.startswith(b"HTTP/1.1 200 OK\r\n"))
            self.assertNotIn(b"Link", head)
            self.assertEqual(json.loads(body.decode("utf-8"))["id"], "chatcmpl-made-up-%d" % number)
        self.assertEqual(self.finish()["status"], "recorded")

    def test_multipart_upload_passes(self):
        # The header parser reports defects for these headers, but it loses no line.
        self.record(lambda *_: [http(b"--b--", "200 OK", "multipart/mixed; boundary=b")])
        body = b'--b\r\nContent-Disposition: form-data; name="x"\r\n\r\n1\r\n--b--\r\n'
        for kind in (b"multipart/form-data; boundary=b", b"multipart/form-data", b"message/rfc822"):
            raw = post(body, "X-Last: 1", path="/v1/audio/transcriptions").replace(b"application/json", kind)
            head, reply = self.send(raw)
            self.assertEqual((head.split(b"\r\n")[0], reply), (b"HTTP/1.1 200 OK", b"--b--"))
            self.assertEqual(self.server.received[-1][1], body)
            self.assertIn(("X-Last", "1"), headers(self.server.received[-1][0]))
        self.assertEqual(self.finish()["counts"], {"other_model_call": 3})

    def test_large_bodies_pass_and_are_marked(self):
        big = json.dumps({"model": "m", "messages": [], "x": "y" * (replay.PLAN_BYTES + 1)}).encode("ascii")
        reply = json.dumps({"x": "y" * (replay.REPLY_BYTES + 1)}).encode("ascii")
        self.record(lambda number, *_: [http(b"{}" if number == 1 else reply)])
        # curl sends this header with a large body.
        with self.connect() as client, client.makefile("rb") as stream:
            client.sendall(post(b"", "Expect: 100-continue").replace(
                b"Content-Length: 0", b"Content-Length: %d" % len(big)))
            self.assertTrue(stream.readline().startswith(b"HTTP/1.1 100"))
            stream.readline()
            client.sendall(big)
            read_message(stream, "POST")
        self.assertEqual(self.server.received[0][1], big)
        self.assertEqual(self.send(post(turn(1)))[1], reply)
        self.refused("request_too_large", reply_too_large=1)

    def test_other_methods_and_paths(self):
        self.record()
        for raw in (b"GET /v1/models?x=%2F&y HTTP/1.1\r\nHost: localhost\r\n\r\n",
                    b"HEAD //health HTTP/1.1\r\nHost: localhost\r\n\r\n",
                    b"DELETE /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n",
                    b"GET /v1/models HTTP/1.0\r\n\r\n", post(b"{}", path="/v1/embeddings")):
            self.send(raw)
            self.assertEqual(self.server.received[-1][0].split(b" ")[:2], raw.split(b" ")[:2])
        for number in (1, 2):
            self.send(post(turn(number)))
        result = self.finish()
        self.assertEqual((result["status"], result["counts"]),
                         ("recorded", {"other_path": 5, "recorded": 2}))


class Marking(Case):
    def test_failed_call_and_its_retry(self):
        self.record(lambda number, head, body: [
            http(b'{"error":"PRIVATE"}', "500 Oops") if number == 2 else http(answer(number, json.loads(body.decode())))])
        self.send(post(turn(1)))
        head, body = self.send(post(turn(2)))
        self.assertEqual((head.split(b"\r\n")[0], body), (b"HTTP/1.1 500 Oops", b'{"error":"PRIVATE"}'))
        self.send(post(turn(2)))
        self.refused("retried_call", failed_call=1, recorded=1)

    def test_retry_count_of_the_openai_client(self):
        self.record()
        self.send(post(turn(1), "x-stainless-retry-count: 1"))
        self.refused("retried_call")

    def test_redirect_is_returned_not_followed(self):
        other = self.stand_in()
        self.record(lambda *_: [http(b"", "307 Temporary Redirect", "text/plain", "Location: " + other.url)])
        head, _ = self.send(post(turn(1)))
        self.assertIn(("Location", other.url), headers(head))
        self.assertEqual(other.received, [])
        self.refused("failed_call")

    def test_reply_cut_by_the_server(self):
        whole = http(answer(1, json.loads(turn(1).decode())))
        chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"id\"\r\n"
        cuts = [whole[:-9], chunked, chunked + b"9\r\nab"]
        self.record(lambda number, *_: [cuts[number - 1], None])
        for number in (1, 2, 3):
            with self.assertRaises(EOFError):       # the client can see the cut too
                self.send(post(turn(number)))
        result = self.finish()
        self.assertEqual(result["counts"], {"cut_by_server": 3})

    def test_server_closes_without_an_answer(self):
        self.record(lambda *_: [None])
        head, body = self.send(post(turn(1)))
        self.assertTrue(head.startswith(b"HTTP/1.1 502 "))
        self.assertEqual(json.loads(body.decode())["error"]["code"], "cut_by_server")
        self.refused("cut_by_server")

    def test_server_answers_before_it_has_the_whole_request(self):
        sent = answer(1, json.loads(turn(1).decode()))
        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)

        def early():
            server, _ = listener.accept()
            server.recv(1000)
            server.sendall(http(sent))
            server.shutdown(socket.SHUT_RD)
            time.sleep(0.5)
            server.close()
        threading.Thread(target=early, daemon=True).start()
        self.record(url="http://127.0.0.1:%d" % listener.getsockname()[1])
        self.send(post(turn(1, name="x" * (6 << 20))))
        self.refused("cut_by_server")

    def test_slow_server(self):
        self.record(lambda *_: [1.5, None], timeout=0.3)
        self.assertTrue(self.send(post(turn(1)))[0].startswith(b"HTTP/1.1 504 "))
        self.refused("server_timeout")

    def test_unreachable_server(self):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            url = "http://127.0.0.1:%d" % free.getsockname()[1]
        self.record(url=url)
        self.assertTrue(self.send(post(turn(1)))[0].startswith(b"HTTP/1.1 502 "))
        self.refused("server_unreachable")

    def test_application_hangs_up_while_it_waits(self):
        asked = threading.Event()

        def script(*_):
            asked.set()
            yield "wait"
        self.record(script)
        client = self.connect()
        client.sendall(post(turn(1)))
        self.assertTrue(asked.wait(20))
        start = time.monotonic()
        client.close()
        self.assertTrue(self.server.hung_up.wait(20))
        self.assertLess(time.monotonic() - start, 3)    # the call ends now, not after the answer
        self.refused("cut_by_application")

    def test_application_that_closes_only_its_sending_side(self):
        asked = threading.Event()

        def script(*_):
            asked.set()
            yield "wait"
        self.record(script)
        with self.connect() as client, client.makefile("rb") as stream:
            client.sendall(post(turn(1)))
            self.assertTrue(asked.wait(20))
            client.shutdown(socket.SHUT_WR)
            head, body, _ = read_message(stream, "POST")
        self.assertTrue(head.startswith(b"HTTP/1.1 400 "))
        self.assertEqual(json.loads(body.decode())["error"]["code"], "cut_by_application")
        self.refused("cut_by_application")

    def test_application_stops_inside_its_request(self):
        self.record()
        client = self.connect()
        client.sendall(post(turn(1))[:-5])
        client.close()
        self.assertTrue(self.server.hung_up.wait(20))
        self.assertEqual(self.server.received, [])
        self.refused("cut_by_application")

    def test_bodies_that_cannot_be_saved(self):
        packed = gzip.compress(b"{}")
        body = turn(1)
        cases = {
            "reply_compressed": (post(body), http(packed, "200 OK", "application/json", "Content-Encoding: gzip")),
            "reply_not_plain_json": (post(body), http(b'{"a":1,"a":2}')),
            "request_not_plain_json": (post(b'{"a":1}, "position":9,"x":{}'), http(b"{}")),
            "request_compressed": (post(gzip.compress(body), "Content-Encoding: gzip"), http(b"{}")),
            "other_model_call": (post(body, path="/v1/completions"), http(b"{}")),
            "streamed_call": (post(body), http(b"data: [DONE]\n\n", "200 OK", "text/event-stream")),
            "invalid_session_name": (post(body, "X-CacheCheck-Session: \u00e9"), http(b"{}")),
        }
        for number, (reason, (request, reply)) in enumerate(cases.items()):
            with self.subTest(reason=reason):
                self.out = self.root / str(number)
                self.record(lambda *_: [reply])
                _, got = self.send(request)
                self.assertEqual(got, reply.partition(b"\r\n\r\n")[2])
                self.assertEqual(self.server.received[0][1], request.partition(b"\r\n\r\n")[2])
                self.refused(reason)

    def test_unclear_requests_do_not_reach_the_server(self):
        body = turn(1)
        unclear = [post(body, "Content-Length: 5"), post(body, "Transfer-Encoding: chunked"),
                   post(body, path="http://other.example/v1/chat/completions"), b"PRIVATE\r\n\r\n",
                   b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n-5\r\n"]
        self.record()
        for raw in unclear:
            head, reply = self.send(raw)
            self.assertTrue(head.startswith(b"HTTP/1.1 400 "), head)
            self.assertNotIn(b"PRIVATE", head + reply)
        self.assertEqual(self.server.received, [])
        self.assertEqual(self.finish()["counts"], {"unreadable_request": 5})

    def test_header_lines_that_cannot_be_read(self):
        lines = ("Bad Header: PRIVATE", "PRIVATE", ": PRIVATE", "From PRIVATE")
        good = http(answer(1, json.loads(turn(1).decode())))
        self.record(lambda number, *_: [good.replace(b"Server: stand-in", lines[number - 1].encode())])
        for line in lines:
            for place in (b"Host: ", b"Content-Type: ", b"Content-Length: "):
                raw = post(turn(1), "Authorization: Bearer " + SECRET).replace(
                    place, line.encode() + b"\r\n" + place)
                head, body = self.send(raw)
                self.assertTrue(head.startswith(b"HTTP/1.1 400 "), head)
                self.assertEqual(json.loads(body.decode())["error"]["code"], "unreadable_request")
        self.assertEqual(self.server.received, [])
        for number in range(len(lines)):        # the same in a reply
            head, body = self.send(post(turn(1), "X-CacheCheck-Session: %d" % number))
            self.assertTrue(head.startswith(b"HTTP/1.1 502 "), head)
            self.assertNotIn(b"PRIVATE", head + body)
            self.assertEqual(json.loads(body.decode())["error"]["code"], "unreadable_reply")
        self.assertEqual(self.finish()["counts"], {"unreadable_request": 12, "unreadable_reply": 4})


class Sessions(Case):
    def test_two_mixed_conversations_need_names(self):
        self.record()
        for number in (1, 2):
            for name in ("PRIVATE-a", "PRIVATE-b"):
                self.send(post(turn(number, name)))
        session, = self.finish()["sessions"]
        self.assertEqual((session["status"], session["reason"], session["import_reason"], session["position"]),
                         ("refused", "not_one_conversation", "history_prefix_changed", 2))
        self.assertEqual(os.listdir(str(self.out)), ["calls.jsonl"])

    def test_named_conversations_at_the_same_time(self):
        self.record(lambda number, head, body: [0.01, http(answer(number, json.loads(body.decode())))])
        names = ["PRIVATE-%d" % i for i in range(12)]
        problems = []

        def talk(name):
            try:
                for number in (1, 2, 3):
                    body = turn(number, name)
                    _, reply = self.send(post(body, "X-CacheCheck-Session: " + name))
                    assert json.loads(reply.decode("utf-8"))["usage"]["prompt_tokens"] == 10 * (2 * number - 1)
            except Exception as error:
                problems.append(error)
        threads = [threading.Thread(target=talk, args=(name,)) for name in names]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(problems, [])
        result = self.finish()
        self.assertEqual((result["status"], len(result["sessions"])), ("recorded", 12))
        found = set()
        for session in result["sessions"]:
            path = self.out / session["file"]
            self.assertEqual(self.imported(path, 3)["status"], "valid_trace")
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            name = rows[0]["session_id"]
            self.assertEqual([replay._encode(r["request"]) for r in rows],
                             [replay._encode(json.loads(turn(n, name).decode())) for n in (1, 2, 3)])
            found.add(name)
        self.assertEqual(found, set(names))
        self.assertNotIn(b"cachecheck", b"".join(h for h, _ in self.server.received).lower())

    def test_a_bad_session_does_not_spoil_another(self):
        self.record()
        for number in (1, 2):
            self.send(post(turn(number), "X-CacheCheck-Session: good"))
        self.send(post(turn(1), "X-CacheCheck-Session: short"))
        result = self.finish()
        self.assertEqual((result["status"], result["exit_code"]), ("partly_recorded", 2))
        self.assertEqual([s.get("reason") for s in result["sessions"]], [None, "fewer_than_two_calls"])

    def test_calls_that_overlap(self):
        both = threading.Barrier(2)

        def script(number, head, body):
            both.wait(20)
            return [http(answer(number, json.loads(body.decode())))]
        self.record(script)
        threads = [threading.Thread(target=self.send, args=(post(turn(n)),)) for n in (1, 2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(self.finish()["sessions"][0]["reason"], "calls_overlap")

    def test_rewritten_history_needs_the_option(self):
        for history, status in ((None, "refused"), ("transformed", "trace_written")):
            self.out = self.root / str(history)
            self.record(history=history)
            for name in ("PRIVATE-a", "PRIVATE-b"):
                self.send(post(turn(1, name)))
            session, = self.finish()["sessions"]
            self.assertEqual(session["status"], status)
        self.assertEqual(session["history_status"], "unverified")

    def test_the_import_check_uses_the_parser_of_replay(self):
        """An option that replay.py adds later gets its default from that parser."""
        seen, real = [], replay._import_trace

        def check(args):
            seen.append(getattr(args, "command", None))
            return real(args)

        self.record()
        for number in (1, 2):
            self.send(post(turn(number)))
        with patch.object(replay, "_import_trace", check):
            session, = self.finish()["sessions"]
        self.assertEqual((session["status"], set(seen)), ("trace_written", {"import"}))

    def test_too_many_calls_and_none(self):
        self.record()
        with patch.object(replay, "MAX_REQUESTS", 2):
            for number in (1, 2, 3):
                self.send(post(turn(number)))
            self.assertEqual(self.finish()["sessions"][0]["reason"], "too_many_calls")
        self.out = self.root / "empty"
        self.record()
        self.send(b"GET /health HTTP/1.1\r\n\r\n")
        result = self.finish()
        self.assertEqual((result["reason"], result["exit_code"]), ("no_chat_calls", 2))


    def test_calls_on_different_routes(self):
        self.record()
        routes = ("/v1/chat/completions?key=" + SECRET, "/PRIVATE/v1/chat/completions?key=" + SECRET,
                  "/v1/chat/completions?key=other")
        for name, second in zip("abc", routes):
            self.send(post(turn(1), "X-CacheCheck-Session: " + name, path=routes[0]))
            self.send(post(turn(2), "X-CacheCheck-Session: " + name, path=second))
        result = self.finish()
        self.assertEqual((result["status"], result["exit_code"]), ("partly_recorded", 2))
        self.assertEqual([s["status"] for s in result["sessions"]],
                         ["trace_written", "mixed_routes", "mixed_routes"])
        self.assertEqual(result["sessions"][1]["explanation"], record.MIXED_ROUTES)
        self.assertEqual(sorted(os.listdir(str(self.out))), ["calls.jsonl", "trace-1.jsonl"])
        self.assertNotIn("chat/completions", json.dumps(result) + (self.out / "calls.jsonl").read_text())

    def test_same_reply_in_two_sessions(self):
        """Calls 1 to 6 are the sessions a, b and c. Call 4 gets the reply of call 2 again."""
        for name, old, new, status in (
                ("copy", b"", b"", "refused"),
                ("text", b'"created": 1,', b'"created":1,  "service_tier": "x",', "refused"),
                ("null", b'"index": 0,', b'"index": 0, "matched_stop": null,', "refused"),
                ("created", b'"created": 1,', b'"created": 2,', "trace_written"),
                ("answer", b"Made-up reply", b"Another reply", "trace_written")):
            def script(number, head, body):
                reply = answer(2 if number == 4 else number, json.loads(body.decode()))
                self.assertIn(old, reply)
                return [http(reply.replace(old, new) if old and number == 4 else reply)]
            with self.subTest(changed=name):
                self.out = self.root / name
                self.record(script)
                for name in "abc":
                    for number in (1, 2):
                        self.send(post(turn(number), "X-CacheCheck-Session: " + name))
                result = self.finish()
                self.assertEqual([s["status"] for s in result["sessions"]],
                                 [status, status, "trace_written"])
                self.assertEqual([s.get("reason") for s in result["sessions"][:2]],
                                 ["reply_in_two_sessions" if status == "refused" else None] * 2)
                traces = [s["file"] for s in result["sessions"] if "file" in s]
                self.assertEqual(sorted(os.listdir(str(self.out))), ["calls.jsonl"] + traces)
                self.assertEqual(result["exit_code"], 2 if status == "refused" else 0)

    def test_reply_of_a_call_that_is_not_usable_is_compared_too(self):
        """Session a has a retry or a compressed reply. Session b gets the same replies again."""
        def same(number, head, body):
            return [http(answer((number - 1) % 2 + 1, json.loads(body.decode())))]
        for name, script, extra, reason in (
                ("retry", same, ["X-Stainless-Retry-Count: 1"], "reply_in_two_sessions"),
                ("gzip", self.repeated(gzip.compress, "gzip"), [], "reply_in_two_sessions"),
                ("deflate", self.repeated(zlib.compress, "deflate"), [], "reply_in_two_sessions"),
                ("other", self.repeated(lambda raw: b"br" + raw, "br"), [], None)):
            with self.subTest(name=name):
                self.out = self.root / name
                self.record(script)
                for session in "ab":
                    for number in (1, 2):
                        self.send(post(turn(number), "X-CacheCheck-Session: " + session,
                                       *(extra if session == "a" else [])))
                result = self.finish()
                self.assertEqual([s.get("reason") for s in result["sessions"]],
                                 ["session_has_unusable_call", reason])

    @staticmethod
    def repeated(pack, coding):
        """Calls 3 and 4 get the replies of calls 1 and 2 again, which came packed."""
        def script(number, head, body):
            reply = answer((number - 1) % 2 + 1, json.loads(body.decode()))
            return [http(pack(reply), "200 OK", "application/json", "Content-Encoding: " + coding)
                    if number < 3 else http(reply)]
        return script

    def test_two_different_names_for_one_call(self):
        self.record()
        for second in ("a", "b"):
            self.send(post(turn(1), "X-CacheCheck-Session: a", "x-cachecheck-session: " + second))
        self.assertEqual(self.finish()["counts"], {"recorded": 1, "invalid_session_name": 1})


class Stopping(Case):
    """The summary, the capture and the traces always tell the same."""

    def agree(self, result):
        rows = self.rows()[1:]
        self.assertEqual(result["calls"], len(rows))
        self.assertEqual(result["counts"], Counter(r["reason"] or "recorded" for r in rows))
        for session in result["sessions"]:
            if "file" in session:
                lines = (self.out / session["file"]).read_bytes().splitlines()
                self.assertEqual(len(lines), session["calls"])
        return result

    def late(self, client, stream, raw):
        """One more request on a connection that was open before the stop."""
        client.sendall(raw)
        head, body, _ = read_message(stream, "POST")
        self.assertTrue(head.startswith(b"HTTP/1.1 503 "), head)
        self.assertIn(("Connection", "close"), headers(head))
        self.assertEqual(json.loads(body.decode())["error"]["code"], "recorder_stopping")
        self.assertEqual(stream.read(), b"")

    def test_idle_connections_send_one_more(self):
        self.record()
        idle = []
        for number in range(4):
            client = self.connect()
            idle.append((client, client.makefile("rb")))
            self.addCleanup(idle[-1][1].close)
            client.sendall(b"GET /health HTTP/1.1\r\n\r\n")
            read_message(idle[-1][1], "GET")
        for number in (1, 2):
            self.send(post(turn(number)))
        # The last body is far larger than what one read of the recorder takes.
        requests = [post(turn(3)), b"GET /health HTTP/1.1\r\n\r\n", post(turn(3), path="/v1/completions"),
                    post(turn(3, name="x" * (1 << 20)))]
        self.recorder.shutdown()
        self.late(*idle[0], requests[0])        # before finish()
        real = self.recorder._draft

        def draft(*args):
            self.late(*idle[1], requests[1])    # after the last row of the capture
            real(*args)
            self.late(*idle[2], requests[2])
            return "append_only"
        self.recorder._draft = draft
        result = self.agree(self.finish())
        self.late(*idle[3], requests[3])        # after the traces
        self.agree(result)
        self.assertEqual((result["status"], result["counts"]), ("recorded", {"other_path": 4, "recorded": 2}))
        self.assertEqual(len(self.server.received), 6)

    def test_active_request_is_finished_and_a_late_one_refused(self):
        asked, go = threading.Event(), threading.Event()

        def script(number, head, body):
            if number == 3:
                asked.set()
                go.wait(20)
            return [http(answer(number, json.loads(body.decode())))]
        self.record(script)
        with self.connect() as idle, idle.makefile("rb") as stream:
            for number in (1, 2):
                idle.sendall(post(turn(number)))
                read_message(stream, "POST")
            heads = []
            active = threading.Thread(target=lambda: heads.append(self.send(post(turn(3)))[0]))
            active.start()
            self.assertTrue(asked.wait(20))
            real = self.recorder.lock.wait_for

            def wait_for(*args):            # finish() waits for the active call
                threading.Thread(target=late).start()
                return real(*args)

            def late():
                self.late(idle, stream, post(turn(4)))
                go.set()
            with patch.object(self.recorder.lock, "wait_for", wait_for):
                result = self.agree(self.finish())
            active.join(20)
        self.assertTrue(heads[0].startswith(b"HTTP/1.1 200 "))
        self.assertEqual((result["status"], result["counts"]), ("recorded", {"recorded": 3}))
        self.assertEqual(len(self.server.received), 3)

    def test_call_that_ends_after_the_capture_was_closed(self):
        go = threading.Event()

        def script(number, head, body):
            if number == 3:
                return [http(b"{}", "500 Oops")]
            if number == 4:
                go.wait(20)
            return [http(answer(number, json.loads(body.decode())))]
        self.record(script)
        for number in (1, 2):
            self.send(post(turn(number), "X-CacheCheck-Session: good"))
        self.send(post(turn(1)))
        client = self.connect()
        client.sendall(post(turn(1)))       # the same again, so its end gives it another reason
        end = time.monotonic() + 20
        while len(self.server.received) < 4 and time.monotonic() < end:
            time.sleep(0.01)
        self.wait_for_rows(active=1)
        real = self.recorder._draft

        def draft(*args):
            go.set()
            with client.makefile("rb") as stream:
                read_message(stream, "POST")
            return real(*args)
        self.recorder._draft = draft
        with patch.object(record, "STOP_SECONDS", 0.1):
            result = self.agree(self.finish())
        self.assertEqual(result["counts"], {"recorded": 2, "failed_call": 1, "unfinished_at_stop": 1})


class Safety(Case):
    def test_files_of_the_user_in_the_folder_are_kept(self):
        for mine in ("trace-1.jsonl", "trace-1.unchecked"):
            self.out = self.root / mine
            self.record()
            for name in "ab":
                for number in (1, 2):
                    self.send(post(turn(number), "X-CacheCheck-Session: " + name))
            (self.out / mine).write_text("mine")
            result = self.finish()
            self.assertEqual((result["status"], result["exit_code"]), ("partly_recorded", 2))
            self.assertEqual([s.get("reason") for s in result["sessions"]], ["output_exists", None])
            self.assertEqual((self.out / mine).read_text(), "mine")
            self.assertEqual(sorted(os.listdir(str(self.out))), ["calls.jsonl", mine, "trace-2.jsonl"])

    def test_file_of_the_user_that_appears_during_the_stop_is_kept(self):
        self.record()
        for number in (1, 2):
            self.send(post(turn(number)))
        real = self.recorder._draft

        def draft(*args):
            real(*args)
            (self.out / "trace-1.jsonl").write_text("mine")
            return "append_only"
        self.recorder._draft = draft
        self.recorder.shutdown()
        with self.assertRaisesRegex(replay.InvalidReplay, "^output_exists$"):
            self.recorder.finish()
        self.assertEqual((self.out / "trace-1.jsonl").read_text(), "mine")
        self.assertEqual(self.rows()[0]["state"], "incomplete")

    def test_capture_that_another_program_changed_gives_no_trace(self):
        self.record()
        for number in (1, 2):
            self.send(post(turn(number)))
        self.wait_for_rows()
        path = self.out / "calls.jsonl"
        text = path.read_bytes()
        self.assertEqual(text.count(b"Made-up reply 3"), 1)
        with open(str(path), "r+b") as capture:
            capture.write(text.replace(b"Made-up reply 3", b"MADE-UP REPLY 3"))
        session, = self.finish()["sessions"]
        self.assertEqual((session["status"], session["reason"]), ("refused", "capture_changed"))
        self.assertEqual(os.listdir(str(self.out)), ["calls.jsonl"])

    def test_file_that_takes_a_name_at_the_last_moment_is_kept(self):
        for links in (True, False):
            with self.subTest(links=links):
                self.out = self.root / str(links)
                self.record()
                for number in (1, 2):
                    self.send(post(turn(number)))
                path, real = self.out / "trace-1.jsonl", os.link

                def link(draft, target):
                    path.write_text("mine")
                    if links:
                        real(draft, target)
                    raise OSError("no hard links here")
                self.recorder.shutdown()
                with patch.object(record.os, "link", link), \
                        self.assertRaisesRegex(replay.InvalidReplay, "^output_exists$"):
                    self.recorder.finish()
                self.assertEqual(path.read_text(), "mine")
                self.assertEqual(sorted(os.listdir(str(self.out))), ["calls.jsonl", "trace-1.jsonl"])

    def test_folder_without_hard_links(self):
        self.record()
        for number in (1, 2):
            self.send(post(turn(number)))
        with patch.object(record.os, "link", side_effect=OSError("no hard links here")):
            self.assertEqual(self.finish()["status"], "recorded")
        self.assertEqual(sorted(os.listdir(str(self.out))), ["calls.jsonl", "trace-1.jsonl"])

    def test_files_are_private_and_hold_no_credentials(self):
        self.record()
        for number in (1, 2):
            self.send(post(turn(number), "Authorization: Bearer " + SECRET, "X-Api-Key: " + SECRET,
                           "Cookie: " + SECRET, path="/v1/chat/completions?key=" + SECRET))
        self.send(b"GET /v1/models?key=" + SECRET.encode() + b" HTTP/1.1\r\n\r\n")
        self.assertEqual(self.server.received[0][0].count(SECRET.encode()), 4)
        self.assertEqual(self.finish()["status"], "recorded")
        files = sorted(os.listdir(str(self.out)))
        self.assertEqual(files, ["calls.jsonl", "trace-1.jsonl"])
        for name in files:
            self.assertNotIn(SECRET.encode(), (self.out / name).read_bytes())
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE((self.out / name).stat().st_mode), 0o600)
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.out.stat().st_mode), 0o700)
        self.assertEqual(self.rows()[0]["state"], "complete")

    def test_foreign_host_name_is_refused(self):
        self.record(hosts=["Host.Docker.Internal"])
        foreign = ("evil.example", "evil.example:%d" % self.port, "127.0.0.1.evil.example", "localhost.evil.example",
                   "192.168.1.2", "", "127.0.0.1@evil.example")
        for name in foreign:
            with self.subTest(host=name):
                head, body = self.send(post(turn(1)).replace(b"Host: localhost", b"Host: " + name.encode()))
                self.assertTrue(head.startswith(b"HTTP/1.1 403 "), head)
                self.assertEqual(json.loads(body.decode())["error"]["code"], "host_not_allowed")
        self.send(post(turn(1), "Host: evil.example"))      # a second one
        self.assertEqual(self.server.received, [])
        for number, name in enumerate(("LOCALHOST:1", "127.0.0.1:%d" % self.port, "[::1]:8900",
                                       "host.docker.internal:8900"), 1):
            self.send(post(turn(number)).replace(b"Host: localhost", b"Host: " + name.encode()))
        result = self.finish()      # the refused calls do not spoil the session
        self.assertEqual((result["status"], result["counts"]), ("recorded", {"host_not_allowed": 8, "recorded": 4}))

    def test_request_without_a_host_name_is_accepted(self):
        self.record()
        for number in (1, 2):
            self.send(post(turn(number)).replace(b"Host: localhost\r\n", b""))
        self.assertEqual(len(self.server.received), 2)
        self.assertEqual(self.finish()["counts"], {"recorded": 2})

    def test_installed_command_that_is_not_on_the_path(self):
        args = argparse.Namespace(out="recording", history=None)
        for found, words in (("/x/llm-cachecheck-replay", ["llm-cachecheck-replay"]),
                             (None, [sys.executable, "-m", "llm_cachecheck.replay"])):
            with patch.object(record, "__package__", "llm_cachecheck"), \
                    patch.object(record.shutil, "which", return_value=found):
                command = record._command(args, {"file": "trace-1.jsonl", "calls": 3})
            self.assertEqual(shlex.split(command)[:len(words) + 1], words + ["import"])

    def test_printed_command_works_in_any_folder(self):
        self.record()
        for number in (1, 2, 3):
            self.send(post(turn(number)))
        session, = self.finish()["sessions"]
        self.out.rename(self.root / "-rec")
        args = argparse.Namespace(out="-rec", history=None)
        before = os.getcwd()
        self.addCleanup(os.chdir, before)
        os.chdir(str(self.root))
        words = shlex.split(record._command(args, session))
        os.chdir(before)
        done = subprocess.run([sys.executable, "-B"] + words[1:], cwd=str(HERE), stdout=subprocess.PIPE)
        self.assertEqual((done.returncode, json.loads(done.stdout.decode())["status"]), (0, "plan_written"))
        self.assertTrue((self.root / "-rec" / "trace-1-plan.json").is_file())

    def test_own_address_as_server_is_refused(self):
        def start(host, port, **kwargs):
            url = urlsplit("http://%s:%d/v1" % (host, port))
            return record.Recorder((kwargs.get("listen", "127.0.0.1"), port), url, self.out)
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        for host, listen in (("127.0.0.1", "127.0.0.1"), ("localhost", "127.0.0.1"), ("127.0.0.1", "0.0.0.0")):
            with self.subTest(host=host, listen=listen):
                with self.assertRaisesRegex(replay.InvalidReplay, "^invalid_upstream$"):
                    start(host, port, listen=listen)
                self.assertFalse(self.out.exists())
        # The same port on another machine is fine. This address is for documentation only.
        recorder = start("192.0.2.1", port)
        recorder.server_close()
        recorder.capture.close()

    def test_https_checks_certificates(self):
        self.record(url="https://127.0.0.1:1")
        self.assertEqual((self.recorder.tls.verify_mode, self.recorder.tls.check_hostname),
                         (ssl.CERT_REQUIRED, True))

    def test_full_disk(self):
        self.record()
        self.send(post(turn(1)))
        with patch.object(self.recorder, "_write", side_effect=OSError("PRIVATE")):
            self.assertTrue(self.send(post(turn(2)))[0].startswith(b"HTTP/1.1 200 "))
            with self.recorder.lock:
                self.recorder.lock.wait_for(lambda: not self.recorder.active, 20)
        self.recorder.shutdown()
        with self.assertRaisesRegex(replay.InvalidReplay, "^capture_write_failed$"):
            self.recorder.finish()
        self.assertEqual(self.rows()[0]["state"], "incomplete")
        self.assertEqual(os.listdir(str(self.out)), ["calls.jsonl"])

    def test_full_disk_at_the_end_too(self):
        """The row that did not fit is still in the buffer. Closing the file tries to write it again."""
        self.record()
        self.send(post(turn(1)))
        real, full = self.recorder.capture, OSError(28, "No space left on device")

        class Full:
            def __getattr__(self, name):
                return getattr(real, name)

            def write(self, data):
                raise full

            def close(self):
                real.close()
                raise full
        self.recorder.capture = Full()
        self.send(post(turn(2)))
        self.recorder.shutdown()
        with self.assertRaisesRegex(replay.InvalidReplay, "^capture_write_failed$"):
            self.recorder.finish()

    def three_sessions(self):
        self.record()
        for name in "abc":
            for number in (1, 2, 3):
                self.send(post(turn(number), "X-CacheCheck-Session: " + name))
        self.recorder.shutdown()

    def nothing_to_import(self):
        self.assertEqual(self.rows()[0]["state"], "incomplete")
        names = os.listdir(str(self.out))
        for name in names:
            for expected in (2, 3, 4):
                self.assertEqual(self.imported(self.out / name, expected)["exit_code"], 2, (name, expected))
        return names

    def test_import_refuses_every_file_until_the_end(self):
        self.three_sessions()
        # Look at the folder at each step, as after a kill at that moment.
        real_slice, real_import, real_rename = self.recorder._slice, replay._import_trace, os.rename
        seen, renamed = [], []

        def look():
            with patch.object(replay, "_import_trace", real_import):
                seen.append(self.nothing_to_import())

        def slice_(where):
            look()
            return real_slice(where)

        def import_(options):
            look()
            return real_import(options)

        def rename(*names):
            if not renamed:         # all sessions are written and checked
                look()
            renamed.append(names)
            real_rename(*names)
        with patch.object(self.recorder, "_slice", slice_), patch.object(replay, "_import_trace", import_), \
                patch.object(os, "rename", rename):
            self.assertEqual(self.recorder.finish()["status"], "recorded")
        self.assertEqual(sorted(seen[-1]), ["calls.jsonl"] + ["trace-%d.unchecked" % n for n in (1, 2, 3)])
        self.assertGreater(len(seen), 20)
        self.assertEqual(self.rows()[0]["state"], "complete")
        for number in (1, 2, 3):
            self.assertEqual(self.imported(self.out / ("trace-%d.jsonl" % number), 3)["status"], "valid_trace")

    def test_failure_between_two_traces_is_not_complete(self):
        self.three_sessions()
        real = os.truncate

        def truncate(path, size):
            if str(path).endswith("trace-2.jsonl"):
                raise OSError("PRIVATE")
            real(path, size)
        with patch.object(os, "truncate", truncate), self.assertRaises(OSError):
            self.recorder.finish()
        self.assertEqual(self.rows()[0]["state"], "incomplete")
        self.assertEqual(sorted(os.listdir(str(self.out))), ["calls.jsonl", "trace-1.jsonl", "trace-2.jsonl"])
        self.assertEqual(self.imported(self.out / "trace-1.jsonl", 3)["status"], "valid_trace")
        for expected in (2, 3, 4):
            self.assertEqual(self.imported(self.out / "trace-2.jsonl", expected)["exit_code"], 2)

    def test_plan_size_limit_is_the_one_of_the_import(self):
        self.three_sessions()
        self.recorder.finish()
        plan = self.root / "plan.json"
        with redirect_stdout(io.StringIO()):
            replay.main(["import", str(self.out / "trace-1.jsonl"), "--expected", "3", "--target", "2",
                         "--out", str(plan)])
        for limit, reason in ((plan.stat().st_size, None), (plan.stat().st_size - 1, "plan_too_large")):
            self.out = self.root / str(limit)
            self.record()
            for number in (1, 2, 3):
                self.send(post(turn(number), "X-CacheCheck-Session: a"))
            with patch.object(replay, "PLAN_BYTES", limit):
                session, = self.finish()["sessions"]
                self.assertEqual(session.get("reason"), reason)
                if reason is None:
                    self.assertEqual(self.imported(self.out / "trace-1.jsonl", 3)["status"], "valid_trace")

    def test_capture_limit(self):
        self.record()
        with patch.object(record, "CAPTURE_BYTES", 900):
            for number in (1, 2):
                self.send(post(turn(number)))
            self.refused("capture_full", recorded=1)

    def test_bad_arguments(self):
        good = ["--upstream", "http://127.0.0.1:1/v1", "--out", str(self.out)]
        taken = self.stand_in()
        self.root.joinpath("there").mkdir()
        cases = [(["--port", "x"], "invalid_arguments"), (["--timeout", "nan"], "invalid_arguments"),
                 (["--port", "70000"], "invalid_arguments"), (["--out", "again"], "duplicate_option"),
                 (["--port", taken.url.rpartition(":")[2]], "cannot_listen")]
        cases = [(good + extra, reason) for extra, reason in cases]
        cases += [(["--upstream", good[1], "--out", str(self.root / "there")], "output_exists"),
                  (["--upstream", good[1], "--port", "0", "--out", str(self.root / "no" / "folder")], "file_error")]
        cases += [(["--upstream", url, "--out", str(self.out)], "invalid_upstream") for url in (
            "127.0.0.1:8080", "ftp://x", "http://PRIVATE:PRIVATE@x", "http://x/?PRIVATE", "http://x:99999",
            "http://x/v1/chat/completions", "http://")]
        for argv, reason in cases:
            with self.subTest(argv=argv):
                out = io.StringIO()
                with redirect_stdout(out), redirect_stderr(out):
                    self.assertEqual(record.main(argv), 2)
                self.assertEqual(json.loads(out.getvalue())["reason"], reason)
                self.assertNotIn("PRIVATE", out.getvalue())
        self.assertFalse(self.out.exists())


@unittest.skipUnless(os.name == "posix", "uses POSIX signals")
class Command(Case):
    def start(self, *extra, script=None):
        self.server = self.stand_in(script)
        self.process = subprocess.Popen(
            [sys.executable, "-B", str(HERE / "record.py"), "--upstream", self.server.url + "/v1",
             "--port", "0", "--out", str(self.out)] + list(extra), cwd=str(HERE),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.addCleanup(self.process.communicate)
        self.addCleanup(self.process.kill)
        # Read all of it here. communicate() does not return what is already buffered.
        intro = self.process.stderr.readline()
        self.port = int(intro.rpartition(":")[2].partition("/")[0])
        while not intro.endswith("Stop with Ctrl-C.\n"):
            intro += self.process.stderr.readline()
        return intro

    def stop(self, how):
        self.process.send_signal(how)
        return self.process.communicate(timeout=30)

    def test_clean_stop_prints_a_working_import_command(self):
        for how in (signal.SIGINT, signal.SIGTERM):
            self.out = self.root / ("rec ording %d" % how)
            intro = self.start()
            self.assertEqual(intro.splitlines()[0], "Recording. Set the base URL of your application "
                                                    "to http://127.0.0.1:%d/v1" % self.port)
            self.assertNotIn("Warning", intro)
            for number in (1, 2, 3):
                self.send(post(turn(number), "Authorization: Bearer " + SECRET))
            out, err = self.stop(how)
            self.assertEqual(self.process.returncode, 0)
            self.assertNotIn("PRIVATE", out)
            self.assertEqual(err, "")
            report, following, _ = out.splitlines()
            self.assertEqual(json.loads(report)["counts"], {"recorded": 3})
            words = shlex.split(following)
            self.assertEqual(words[:4], ["Next:", "python3", str(HERE / "replay.py"), "import"])
            # It has to work in any folder.
            done = subprocess.run([sys.executable, "-B"] + words[2:], cwd=str(self.root), stdout=subprocess.PIPE)
            self.assertEqual((done.returncode, json.loads(done.stdout.decode())["status"]), (0, "plan_written"))
            plan = os.path.realpath(str(self.out / "trace-1-plan.json"))
            self.assertEqual(words[5:10], ["--expected", "3", "--target", "2", "--out"])
            self.assertEqual(os.path.realpath(words[10]), plan)
            # The saved plan is what the next step of the guide reads.
            done = subprocess.run([sys.executable, "-B", str(HERE / "replay.py"), "validate", plan], stdout=subprocess.PIPE)
            self.assertEqual(done.returncode, 0)

    def test_ctrl_c_at_any_moment_of_the_wait(self):
        """Python runs the handler in the main thread, also while this thread holds a lock."""
        early = '''
import os, signal, sys, threading
sys.path.insert(0, sys.argv.pop(1))
import record
seen = []
def line(frame, event, arg):
    if event == "line" and len(seen) == 3:
        seen.append(1)
        os.kill(os.getpid(), signal.SIGINT)
    return line
def call(frame, event, arg):
    if (threading.current_thread() is threading.main_thread() and frame.f_code.co_name == "wait"
            and frame.f_code.co_filename == threading.__file__ and "waiter" in frame.f_code.co_varnames
            and len(seen) < 3):
        seen.append(1)
        return line
sys.settrace(call)
sys.exit(record.main(sys.argv[1:]))
'''
        self.server = self.stand_in(None)
        process = subprocess.Popen(
            [sys.executable, "-B", "-c", early, str(HERE), "--upstream", self.server.url + "/v1", "--port", "0",
             "--out", str(self.out)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.addCleanup(process.communicate)
        self.addCleanup(process.kill)
        while not process.stderr.readline().endswith("Stop with Ctrl-C.\n"):
            pass
        time.sleep(1)
        process.send_signal(signal.SIGINT)
        out, _ = process.communicate(timeout=10)
        self.assertEqual(json.loads(out.splitlines()[0])["reason"], "no_chat_calls")

    def test_killed_recorder_leaves_nothing_that_import_accepts(self):
        self.start()
        for number in (1, 2, 3):
            self.send(post(turn(number)))
        end = time.monotonic() + 20
        while len(self.rows()) < 4 and time.monotonic() < end:
            time.sleep(0.02)
        self.stop(signal.SIGKILL)
        self.assertEqual(os.listdir(str(self.out)), ["calls.jsonl"])
        self.assertEqual([self.rows()[0]["state"], len(self.rows())], ["incomplete", 4])
        for expected in (2, 3, 4):
            report = self.imported(self.out / "calls.jsonl", expected)
            self.assertEqual((report["exit_code"], report["reason"], report["position"]),
                             (2, "invalid_trace_record", 1))

    def test_kill_during_the_stop(self):
        text = "PRIVATE" * 10000
        cut = 0
        for i in range(8):
            self.out = self.root / str(i)
            self.start()
            for name in "abcd":
                for number in (1, 2, 3):
                    self.send(post(turn(number, text), "X-CacheCheck-Session: " + name))
            self.process.send_signal(signal.SIGINT)
            end = time.monotonic() + 20
            while time.monotonic() < end and not (self.out / "trace-1.unchecked").exists():
                time.sleep(0.001)
            time.sleep(0.01 * i)
            self.stop(signal.SIGKILL)
            names = os.listdir(str(self.out))
            if self.rows()[0]["state"] == "complete":
                self.assertEqual(sorted(names), ["calls.jsonl"] + ["trace-%d.jsonl" % n for n in (1, 2, 3, 4)])
                continue
            cut += 1
            for name in names:
                if not name.startswith("trace-") or name.endswith(".unchecked"):
                    for expected in (2, 3, 4):
                        self.assertEqual(self.imported(self.out / name, expected)["exit_code"], 2)
        self.assertGreater(cut, 0)

    def test_stop_during_a_call(self):
        asked = threading.Event()

        def script(number, head, body):
            if number == 3:
                asked.set()
                yield 60
            yield http(answer(number, json.loads(body.decode())))
        self.start(script=script)
        for number in (1, 2):
            self.send(post(turn(number)))
        self.connect().sendall(post(turn(3)))
        self.assertTrue(asked.wait(20))
        out, _ = self.stop(signal.SIGINT)
        report, hint, _ = out.split("\n")
        report = json.loads(report)
        self.assertIn("RECORD.md", hint)
        self.assertEqual(report["counts"], {"recorded": 2, "unfinished_at_stop": 1})
        self.assertEqual(report["sessions"][0]["reason"], "session_has_unusable_call")
        self.assertEqual(self.rows()[-1]["reason"], "unfinished_at_stop")

    def test_other_address_gives_a_warning(self):
        intro = self.start("--listen", "0.0.0.0")
        self.assertIn("http://0.0.0.0:", intro)
        self.assertIn("Warning: other machines can reach this address.", intro)


if __name__ == "__main__":
    unittest.main()
