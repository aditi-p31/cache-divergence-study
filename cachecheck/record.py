#!/usr/bin/env python3
"""Record an application's chat calls as a trace for llm-cachecheck-replay import.

Runs a small pass-through between the application and its OpenAI-compatible
server. The bodies are passed on unchanged in both directions. Stop it with
Ctrl-C. The recording is private: it holds every prompt and answer.
See RECORD.md in the CacheCheck repository.
"""

import argparse
from collections import Counter
import copy
from email import errors
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import re
import selectors
import shlex
import shutil
import signal
import socket
import ssl
import sys
import threading
import time
from urllib.parse import urlsplit
import zlib

if __package__:
    from . import __version__, replay
    from .log_convert import reply_identity
else:
    from cachecheck import __version__
    from log_convert import reply_identity
    import replay


SESSION_HEADER = "X-CacheCheck-Session"
# The OpenAI Python client sends this count with every call.
RETRY_HEADER = "X-Stainless-Retry-Count"
CAPTURE_BYTES = 16 * replay.TRACE_BYTES
CHUNK = 64 * 1024
CONNECT_SECONDS = 30
STOP_SECONDS = 5
# These belong to one connection, not to the call. A proxy has to end them.
CONNECTION_HEADERS = {"connection", "keep-alive", "proxy-connection", "te", "trailer", "upgrade"}
# A POST to one of these does not generate text. Any other POST may.
NOT_GENERATING = ("/embeddings", "/tokenize", "/detokenize", "/apply-template", "/moderations")
# After one of these the application may send the same request again.
FAILURES = ("failed_call", "cut_by_server", "cut_by_application", "server_timeout",
            "server_unreachable", "tls_failed", "unreadable_reply")
# Both values have the same length, so the end of a run can replace the first one.
INCOMPLETE, COMPLETE = b'"incomplete"', b'"complete"  '
# The last line of a trace that is not finished. The import check refuses the file for it.
UNFINISHED = b'{"state":"incomplete"}\n'
MIXED_ROUTES = ("The calls of this session did not all go to the same route. "
                "A replay sends a session to one route only.")
# The header parser skips lines or stops at one. It has other defects that lose nothing,
# for example for every multipart request, because it does not see the body.
LOST_LINES = (errors.MissingHeaderBodySeparatorDefect, errors.InvalidHeaderDefect,
              errors.FirstHeaderLineIsContinuationDefect, errors.MisplacedEnvelopeHeaderDefect)

_require = replay._require


class _Broken(Exception):
    """The call cannot go on. The reason is one of the fixed words in reference/RECORD.md."""


class _Kept:
    """The hash of a body, and its bytes as long as they fit the limit."""

    def __init__(self, limit):
        self.limit, self.size, self.parts, self.hash = limit, 0, [], hashlib.sha256()

    def add(self, data):
        self.size += len(data)
        self.hash.update(data)
        if self.size <= self.limit:
            self.parts.append(data)
        else:
            self.parts = []

    def json(self, name):
        """Check the body and return it on one line, with every value as it was sent."""
        _require(self.size <= self.limit, name + "_too_large")
        raw = b"".join(self.parts)
        try:
            value = replay._decode(raw, self.limit)
        except (ValueError, RecursionError, OverflowError):
            raise replay.InvalidReplay(name + "_not_plain_json") from None
        # A valid JSON text has line breaks only between values, never inside one.
        return value, raw.replace(b"\r", b" ").replace(b"\n", b" ")


class _Call:
    def __init__(self, number, session):
        self.number, self.session = number, session     # no number: it came after the stop
        self.reason = self.status = self.end = self.where = self.route = self.reply_id = None
        self.written = False
        self.blocks = True      # a call that is missing from the trace spoils its session


class _Watch:
    """End the server's side when the application hangs up, as without the recorder."""

    def __init__(self, client, upstream):
        self.client, self.upstream = client, upstream
        self.lock, self.over, self.hung_up = threading.Lock(), False, False
        threading.Thread(target=self._run, daemon=True).start()

    def _look(self):
        try:
            if self.client.recv(1, socket.MSG_PEEK):
                return      # it already sends its next request
        except OSError:
            pass
        self.hung_up = True
        # The plain socket method also works while another thread reads from TLS.
        socket.socket.shutdown(self.upstream, socket.SHUT_RDWR)

    def _run(self):
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(self.client, selectors.EVENT_READ)
                while not self.over:
                    if selector.select(0.2):
                        with self.lock:
                            if not self.over:
                                self._look()
                        return
        except (OSError, ValueError):
            pass

    def stop(self):
        with self.lock:
            self.over = True
        return self.hung_up


def _replay_import(trace, expected, target, history):
    """Run the replay import check through the argument parser of replay.py.

    An options object built here would lack any option that replay.py adds later.
    """
    trace = str(trace)
    words = ["import", "./" + trace if trace.startswith("-") else trace,
             "--expected", str(expected), "--target", str(target)]
    if history is not None:
        words += ["--history", history]
    return replay._cli(words)


class Recorder(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, address, upstream, folder, timeout=600, history=None, hosts=()):
        self.upstream, self.folder, self.wait = upstream, Path(folder), timeout
        self.history, self.hosts = history, {h.lower() for h in hosts} | {"localhost"}
        self.tls = ssl.create_default_context() if upstream.scheme == "https" else None
        try:
            super().__init__(address, _Handler)
        except (OSError, OverflowError):
            raise replay.InvalidReplay("cannot_listen") from None
        try:
            _require(not self._is_own_address(), "invalid_upstream")
            self.folder.mkdir(mode=0o700)
            self.capture = _create(self.folder / "calls.jsonl")
        except BaseException:
            self.server_close()
            raise
        self.lock = threading.Condition()
        self.clock = self.number = self.active = self.size = 0
        self.calls, self.failed = [], set()
        self.stopping = self.closed = self.capture_lost = False
        self._write(b'{"state":' + INCOMPLETE + b',"schema_version":1,"tool_version":"%s"}\n'
                    % __version__.encode("ascii"))

    def _is_own_address(self):
        """With itself as the server, the recorder would call itself without end."""
        host, port = self.server_address[:2]
        if port != (self.upstream.port or (443 if self.tls else 80)):
            return False
        try:
            found = {a[4][0] for a in socket.getaddrinfo(self.upstream.hostname, port, socket.AF_INET)}
        except (OSError, UnicodeError):
            return False
        return host in found or (host == "0.0.0.0" and any(map(_is_local, found)))

    def allows(self, host):
        """On loopback, take only names of this machine, as a model server on loopback may do.

        A web page can point its own name at 127.0.0.1. The server cannot see that,
        because it gets its own address as Host.
        """
        if not self.server_address[0].startswith("127."):
            return True
        name = re.sub(":[0-9]*$", "", host.strip().lower())
        try:
            return name in self.hosts or ipaddress.ip_address(name.strip("[]")).is_loopback
        except ValueError:
            return False

    def handle_error(self, request, client_address):
        pass    # The default prints a traceback. The call is already marked.

    def _write(self, line):
        """Append one line and return where it starts."""
        start = self.size
        self.capture.write(line)
        self.capture.flush()
        self.size += len(line)
        return start

    def tick(self):
        self.clock += 1
        return self.clock

    def shutdown(self):
        """From here on no call is taken."""
        with self.lock:
            self.stopping = True
        super().shutdown()

    def begin(self, name):
        """Number a call and find its session. A name that cannot be used marks the call."""
        with self.lock:
            if self.stopping:
                return _Call(None, None)
            self.number += 1
            name = name if name is None else name.strip()
            usable = name is None or (replay._label(name) and name.isascii() and len(name) <= 128)
            call = _Call(self.number, name if usable else None)
            if not usable:
                call.reason = "invalid_session_name"
            call.start = self.tick()
            self.calls.append(call)
            self.active += 1
            return call

    def settle(self, call, body_hash):
        """Runs before the application gets the last byte, so before it can call again."""
        with self.lock:
            call.end = self.tick()
            if call.blocks and body_hash is not None:
                key = (call.session, body_hash)
                if key in self.failed:
                    call.reason = "retried_call"
                elif call.reason in FAILURES:
                    self.failed.add(key)

    def finish_call(self, call, request=None, reply=None):
        if call.number is None:
            return
        with self.lock:
            self.active -= 1
            if not self.closed:
                self._row(call, request, reply)
            self.lock.notify_all()

    def _row(self, call, request, reply):
        """Write the row of a call. Only a usable call has its bodies written."""
        if self.capture_lost:
            return
        if call.reason is None and self.size + len(request) + len(reply) > CAPTURE_BYTES:
            call.reason = "capture_full"
        usable = call.reason is None
        row = json.dumps(dict(call=call.number, session=call.session, usable=usable,
                              reason=call.reason, status=call.status)).encode("ascii")
        try:
            if usable:
                head, middle = row[:-1] + b',"request":', b',"response":'
                first = self._write(head + request + middle + reply + b"}\n") + len(head)
                call.where = ((first, len(request), hashlib.sha256(request).digest()),
                              (first + len(request) + len(middle), len(reply),
                               hashlib.sha256(reply).digest()))
            else:
                self._write(row + b"\n")
            call.written = True
        except OSError:
            self.capture_lost = True

    def finish(self):
        """After the server stopped: close the capture and write one trace per session."""
        with self.lock:
            self.stopping = True
            self.lock.wait_for(lambda: not self.active, STOP_SECONDS)
            self.closed = True
            # Copies, because the thread of an unfinished call can still change its own.
            self.calls = [copy.copy(call) for call in self.calls]
            for call in self.calls:
                if not call.written:
                    call.reason = call.reason or "unfinished_at_stop"
                    self._row(call, None, None)
        drafts = []
        try:
            _require(not self.capture_lost, "capture_write_failed")
            sessions, owners = {}, {}
            for call in self.calls:
                if call.blocks:
                    sessions.setdefault(call.session, []).append(call)
                    if call.reply_id is not None:
                        owners.setdefault(call.reply_id, set()).add(call.session)
            self.shared = {reply_id for reply_id, names in owners.items() if len(names) > 1}
            reports = [self._session(number, name, calls, drafts)
                       for number, (name, calls) in enumerate(sessions.items(), 1)]
            # Import refuses every trace up to here, and the whole run is incomplete to the end.
            for draft, size, _ in drafts:
                path = draft.with_suffix(".jsonl")
                _settle(draft, path)
                os.truncate(path, size)
            self.capture.seek(len(b'{"state":'))
            self.capture.write(COMPLETE)
            self.capture.flush()
        finally:
            for draft, _, known in drafts:
                _remove(draft, known)
            try:
                self.capture.close()
            except OSError:     # it tries once more to write the row that did not fit
                _require(not self.capture_lost, "capture_write_failed")
                raise
        good = [r for r in reports if r["status"] == "trace_written"]
        counts = Counter(call.reason or "recorded" for call in self.calls)
        result = dict(status="recorded" if good and len(good) == len(reports) else
                      "partly_recorded" if good else "refused",
                      exit_code=0 if good and len(good) == len(reports) else 2,
                      calls=len(self.calls), counts=dict(counts), sessions=reports)
        if not reports:
            result["reason"] = "no_chat_calls"
        return result

    def _session(self, number, name, calls, drafts):
        """Write and check the trace of a session. finish() makes it usable."""
        report = dict(session=number, named=name is not None, calls=len(calls))
        path = self.folder / ("trace-%d.jsonl" % number)
        try:
            _require(all(call.reason is None for call in calls), "session_has_unusable_call")
            _require(len({call.route for call in calls}) == 1, "mixed_routes")
            _require(len(calls) >= 2, "fewer_than_two_calls")
            _require(len(calls) <= replay.MAX_REQUESTS, "too_many_calls")
            for before, after in zip(calls, calls[1:]):
                _require(before.end < after.start, "calls_overlap")
            draft = path.with_suffix(".unchecked")
            _require(not (os.path.lexists(path) or os.path.lexists(draft)), "output_exists")
            history_status = self._draft(draft, name, calls, drafts)
        except replay.InvalidReplay as error:
            report.update(status="refused", reason=str(error))
            if error.position is not None:
                report["position"] = error.position
            if str(error) in ("history_prefix_changed", "unmatched_assistant_turn", "mixed_models"):
                report.update(reason="not_one_conversation", import_reason=str(error))
            if str(error) == "mixed_routes":
                report.update(status="mixed_routes", explanation=MIXED_ROUTES)
        else:
            report.update(status="trace_written", file=path.name,
                          history_status=history_status)
        return report

    def _draft(self, draft, name, calls, drafts):
        out = _create(draft)
        known = os.fstat(out.fileno())
        try:
            with out:
                for position, call in enumerate(calls, 1):
                    # The first byte is wrong until the last line is there.
                    out.write(b'%s"session_id":%s,"position":%d,"request":%s,"response":%s}\n' % (
                        b"{" if position > 1 else b"#",
                        json.dumps(name or "recording").encode("ascii"), position,
                        self._slice(call.where[0]), self._slice(call.where[1])))
                size = out.tell()
                out.write(UNFINISHED)
                out.flush()
                out.seek(0)
                out.write(b"{")
            try:
                _replay_import(draft, len(calls), 2, self.history)
            except replay.InvalidReplay as error:
                # The import check reads the last line only after it accepted all calls.
                if (str(error), error.position) != ("extra_trace_record", len(calls) + 1):
                    raise
            # The one check of the import that comes later is the size of the plan.
            bodies = [[replay._object(self._slice(call.where[i]).decode("utf-8")) for call in calls]
                      for i in (0, 1)]
            plan = dict(schema_version=1, target=2, requests=bodies[0],
                        baseline=[reply["choices"][0] for reply in bodies[1]])
            _require(len(replay._encode(plan)) + 1 <= replay.PLAN_BYTES, "plan_too_large")
            # Import sees one trace, so it cannot find this.
            _require(self.shared.isdisjoint(call.reply_id for call in calls), "reply_in_two_sessions")
        except BaseException:
            _remove(draft, known)
            raise
        drafts.append((draft, size, known))
        return "unverified" if self.history == "transformed" else "append_only"

    def _slice(self, where):
        start, size, known = where
        self.capture.seek(start)
        data = self.capture.read(size)
        # Another program can have changed the file since.
        _require(hashlib.sha256(data).digest() == known, "capture_changed")
        return data


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def __getattr__(self, name):
        # The base class looks for one method per HTTP verb. All are passed on alike.
        if name.startswith("do_"):
            return self._pass
        raise AttributeError(name)

    def log_message(self, *args):
        pass

    def send_error(self, code, message=None, explain=None):
        """The base class could not read the request. Its own page would repeat the input."""
        call = self.server.begin(None)
        call.reason, self.request_version = "unreadable_request", "HTTP/1.1"
        self._refuse(400, call.reason)
        self.server.finish_call(call)

    def _refuse(self, status, reason):
        """The recorder answers itself, because there is no answer from the server."""
        self.close_connection = True
        raw = json.dumps({"error": {"message": "llm-cachecheck-record: " + reason,
                                    "type": "recorder_error", "code": reason}}).encode("ascii")
        try:
            self.send_response_only(status)
            for name, value in (("Content-Type", "application/json"),
                                ("Content-Length", str(len(raw))), ("Connection", "close")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(raw)
        except OSError:
            pass

    def _pass(self):
        server = self.server
        # Not self.path: the base class can shorten it.
        self.target = self.requestline.split()[1]
        path = self.target.partition("?")[0].rstrip("/")
        if not all(map(server.allows, self.headers.get_all("Host") or [])):
            call = server.begin(None)
            call.reason, call.blocks = "host_not_allowed", False    # it never reaches the server
            self._refuse(403, call.reason)
            server.finish_call(call)
            return
        names = set(self.headers.get_all(SESSION_HEADER) or [None])
        call = server.begin(names.pop() if len(names) == 1 else "")    # two names are no name
        call.route = self.target        # kept in memory only, it can hold a key
        chat = self.command == "POST" and path.endswith("/chat/completions")
        if not chat:
            call.blocks = self.command == "POST" and not path.endswith(NOT_GENERATING)
            call.reason = "other_model_call" if call.blocks else "other_path"
        elif self.headers.get(RETRY_HEADER, "0").strip() != "0":
            call.reason = call.reason or "retried_call"
        self.call, self.settled, self.watch, self.bodies = call, False, None, (None, None)
        self.request_kept = _Kept(replay.PLAN_BYTES)
        self.reply_kept = _Kept(replay.REPLY_BYTES)
        self.reply_type, self.reply_encoding, self.reply = "", "identity", None
        self.all_sent = True
        self.started = False        # True once the application has a part of the answer
        conn = None
        try:
            conn = self._send_request()
            self._send_reply(conn)
        except _Broken as error:
            reason = str(error)
            self.close_connection = True
            self._settle(reason)
            if self.watch is not None and self.watch.hung_up:
                reason = "cut_by_application"       # the recorder ended the call, not the server
            if not self.started:        # an application that closed only one side still listens
                self._refuse({"unreadable_request": 400, "cut_by_application": 400,
                              "server_timeout": 504, "recorder_stopping": 503}.get(reason, 502),
                             reason)
        except BaseException:
            self.close_connection = True
            self._settle("recorder_error")
            raise
        finally:
            if self.watch is not None:
                self.watch.stop()
            if self.reply is not None:
                self.reply.close()
            if conn is not None:
                conn.close()
            server.finish_call(call, *self.bodies)

    def _settle(self, problem=None):
        """Decide what the call is. Only the first problem counts."""
        if self.settled:
            if problem is not None:         # the last bytes did not reach the application
                self.call.reason = self.call.reason or problem
            return
        self.settled = True
        call = self.call
        if self.watch is not None and self.watch.stop():
            problem = "cut_by_application"
        if call.reason is None:
            try:
                self.bodies = self._judge(problem)
            except replay.InvalidReplay as error:
                call.reason = str(error)
        if call.reply_id is None:
            call.reply_id = self._identity()
        self.server.settle(call, self.request_kept.hash.digest())

    def _identity(self):
        """For a call that is not usable. Another session can have got the same reply."""
        kept = self.reply_kept
        if self.call.status != 200 or kept.size > kept.limit:
            return None
        raw = b"".join(kept.parts)
        try:
            if self.reply_encoding != "identity":       # 47: gzip or deflate
                raw = zlib.decompressobj(47).decompress(raw, kept.limit + 1)
            return reply_identity(replay._decode(raw, kept.limit))
        except (ValueError, RecursionError, OverflowError, zlib.error):
            return None

    def _judge(self, problem):
        """Return both bodies if the call is usable. Raise the fixed reason if it is not."""
        try:
            body, request = self.request_kept.json("request")
            unread = None
        except replay.InvalidReplay as error:
            body, unread = {}, str(error)
        _require(not body.get("stream") and "text/event-stream" not in self.reply_type, "streamed_call")
        _require(problem is None, problem)
        _require(self.call.status == 200, "failed_call")
        _require(self.all_sent, "cut_by_server")
        _require(self.headers.get("Content-Encoding", "identity").lower() == "identity",
                 "request_compressed")
        _require(unread is None, unread)
        _require(self.reply_encoding == "identity", "reply_compressed")
        reply, raw = self.reply_kept.json("reply")
        self.call.reply_id = reply_identity(reply)
        return request, raw

    def _request_body(self, chunked, length):
        """Yield the parts of the request body as they arrive."""
        def part(size):
            data = self.rfile.read1(min(size, CHUNK))
            if not data:
                raise _Broken("cut_by_application")
            return data

        try:
            while not chunked and length:
                data = part(length)
                length -= len(data)
                yield data
            while chunked:
                line = self.rfile.readline(1024)
                if not line:
                    raise _Broken("cut_by_application")
                size = line.partition(b";")[0].strip()
                if not re.fullmatch(b"[0-9a-fA-F]{1,15}", size):
                    raise _Broken("unreadable_request")
                size = int(size, 16)
                if not size:
                    while self.rfile.readline(CHUNK).strip():
                        pass                # trailers
                    return
                while size:
                    data = part(size)
                    size -= len(data)
                    yield data
                if self.rfile.readline(3) != b"\r\n":
                    raise _Broken("unreadable_request")
        except OSError:
            raise _Broken("cut_by_application") from None

    def _send_request(self):
        coding = self.headers.get_all("Transfer-Encoding") or []
        lengths = self.headers.get_all("Content-Length") or []
        chunked = [c.strip().lower() for c in coding] == ["chunked"]
        # An unclear length could make the server read another request than the recorder.
        if (_lost_lines(self.headers) or not self.target.startswith("/")
                or (coding and (not chunked or lengths)) or len(lengths) > 1
                or not all(re.fullmatch("[0-9]{1,15}", v.strip()) for v in lengths)):
            raise _Broken("unreadable_request")
        up = self.server.upstream
        options = {} if self.server.tls is None else {"context": self.server.tls}
        conn = (http.client.HTTPSConnection if options else http.client.HTTPConnection)(
            up.hostname, up.port, timeout=min(CONNECT_SECONDS, self.server.wait), **options)
        conn.auto_open = 0
        problem, sending = None, False
        try:
            if self.call.number is None:
                raise _Broken("recorder_stopping")
            conn.connect()
            self.upstream = conn.sock
            self.upstream.settimeout(self.server.wait)
            self._send_headers(conn, up.netloc)
            sending = True
        except _Broken as error:
            problem = str(error)
        except socket.timeout:
            problem = "server_timeout"
        except ssl.SSLError:
            problem = "tls_failed"
        except OSError:
            problem = "server_unreachable"
        except (ValueError, http.client.HTTPException):
            problem = "unreadable_request"
        try:
            # Read the whole body even if the server does not, or the application
            # would miss the answer.
            for data in self._request_body(chunked, int(lengths[0]) if lengths else 0):
                self.request_kept.add(data)
                if sending:
                    try:
                        conn.send(b"%x\r\n%s\r\n" % (len(data), data) if chunked else data)
                    except OSError:         # the server may have answered already
                        sending = self.all_sent = False
            if sending and chunked:
                try:
                    conn.send(b"0\r\n\r\n")
                except OSError:
                    self.all_sent = False
        except _Broken:
            conn.close()
            raise
        if problem:
            conn.close()
            raise _Broken(problem)
        return conn

    def _send_headers(self, conn, host):
        conn.putrequest(self.command, self.target, skip_host=True, skip_accept_encoding=True)
        seen = set()
        named = {n.strip().lower() for v in self.headers.get_all("Connection") or [] for n in v.split(",")}
        named -= {"host", "content-length", "transfer-encoding"}
        for name, value in self.headers.items():
            low = name.lower()
            if low in ("host", "connection"):
                if low not in seen:
                    conn.putheader(name, host if low == "host" else "close")
                seen.add(low)
            elif low not in CONNECTION_HEADERS | named and low != SESSION_HEADER.lower():
                conn.putheader(name, value)
        if "host" not in seen:
            conn.putheader("Host", host)
        if "connection" not in seen:
            conn.putheader("Connection", "close")
        conn.endheaders()

    def _read(self, function, *args):
        """Read from the server and name what went wrong."""
        try:
            return function(*args)
        except socket.timeout:
            problem = "server_timeout"
        except (OSError, http.client.HTTPException, ValueError):
            problem = "cut_by_server"
        raise _Broken(problem)

    def _write(self, data):
        try:
            self.wfile.write(data)
        except OSError:
            raise _Broken("cut_by_application") from None

    def _send_reply(self, conn):
        self.watch = _Watch(self.connection, self.upstream)
        reply = self.reply = self._read(conn.getresponse)
        while 100 <= reply.status < 200 and reply.status != 101:
            reply.headers = None        # begin() reads the next head from the same connection
            self._read(reply.begin)
        self.call.status = reply.status
        if _lost_lines(reply.msg):      # the lost line may say how long the body is
            raise _Broken("unreadable_reply")
        self.reply_type = (reply.getheader("Content-Type") or "").lower()
        self.reply_encoding = (reply.getheader("Content-Encoding") or "identity").lower()
        left = reply.length                         # 0 also for a reply that has no body
        chunked = reply.chunked and left != 0
        if self.request_version != "HTTP/1.1" or (left is None and not chunked):
            self.close_connection = True
        rechunk = chunked and self.request_version == "HTTP/1.1"
        named = {n.strip().lower() for n in (reply.getheader("Connection") or "").split(",")}
        named -= {"content-length", "transfer-encoding"}
        self.send_response_only(reply.status, reply.reason)
        for name, value in reply.msg.items():
            low = name.lower()
            if (low in CONNECTION_HEADERS | named or (chunked and low == "content-length")
                    or (low == "transfer-encoding" and chunked and not rechunk)):
                continue
            self.send_header(name, value)
        if self.close_connection:
            self.send_header("Connection", "close")
        if left == 0:
            self._settle()
        self.started = True
        try:
            self.end_headers()
        except OSError:
            raise _Broken("cut_by_application") from None
        while left != 0:
            data = self._read(reply.read1, CHUNK if left is None else min(CHUNK, left))
            if not data:
                if left is not None:
                    raise _Broken("cut_by_server")
                break
            self.reply_kept.add(data)
            if left is not None:
                left -= len(data)
                if left == 0:
                    self._settle()
            self._write(b"%x\r\n%s\r\n" % (len(data), data) if rechunk else data)
        self._settle()
        if rechunk:
            self._write(b"0\r\n\r\n")


def _lost_lines(headers):
    """True if the parser dropped a line. What it did not read is left as text."""
    rest = headers.get_payload()
    return (any(isinstance(d, LOST_LINES) for d in headers.defects)
            or headers.get_unixfrom() is not None or (isinstance(rest, str) and rest != ""))


def _is_local(address):
    """Only an address of this machine can be bound."""
    with socket.socket() as probe:
        try:
            probe.bind((address, 0))
            return True
        except OSError:
            return False


def _settle(draft, path):
    """Give a draft its name, but never in place of a file that has this name already."""
    try:
        os.link(draft, path)
    except FileExistsError:
        raise replay.InvalidReplay("output_exists") from None
    except OSError:         # no hard links in this folder
        _require(not os.path.lexists(path), "output_exists")
        os.rename(draft, path)
    else:
        os.unlink(draft)


def _remove(draft, known):
    """Remove a draft of ours, and not a file that has got its name since."""
    if os.path.lexists(draft) and os.path.samestat(os.lstat(draft), known):
        os.unlink(draft)


def _create(path):
    return open(path, "xb+", opener=lambda name, flags: os.open(name, flags, 0o600))


def _upstream(value):
    """The server's address. Its path is only shown, the application sends the full path."""
    try:
        url = urlsplit(value)
        _require(url.scheme in ("http", "https") and url.hostname and url.port != 0
                 and "@" not in url.netloc, "invalid_upstream")
    except ValueError:
        raise replay.InvalidReplay("invalid_upstream") from None
    _require(value.isascii() and value.isprintable() and not set(" ?#") & set(value)
             and not url.path.rstrip("/").endswith("/completions"), "invalid_upstream")
    return url


def _cli(argv):
    parser = replay._Parser(prog="llm-cachecheck-record", description=__doc__, allow_abbrev=False,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--upstream", action=replay._Once, required=True, metavar="URL",
                        help="base URL of the model server, for example http://127.0.0.1:8080/v1")
    parser.add_argument("--out", action=replay._Once, required=True, metavar="FOLDER",
                        help="new private folder for the recording")
    parser.add_argument("--port", type=int, default=8900, help="port to listen on (default 8900)")
    parser.add_argument("--listen", default="127.0.0.1", metavar="ADDRESS",
                        help="IPv4 address to listen on (default 127.0.0.1, this machine only)")
    parser.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                        help="other host name that the application uses for the recorder, for "
                             "example host.docker.internal; may be repeated")
    parser.add_argument("--timeout", type=float, default=600, metavar="SECONDS",
                        help="longest silence of the server before a call is ended (default 600)")
    parser.add_argument("--history", choices=("append-only", "transformed"), action=replay._Once,
                        help="passed to the import check (default append-only)")
    args = parser.parse_args(argv)
    upstream = _upstream(args.upstream)
    _require(0 <= args.port <= 65535 and 0 < args.timeout <= 86400, "invalid_arguments")
    _require(not os.path.lexists(args.out), "output_exists")
    try:
        server = Recorder((args.listen, args.port), upstream, args.out, args.timeout, args.history,
                          args.allow_host)
    except FileExistsError:
        raise replay.InvalidReplay("output_exists") from None
    # Not an Event. Ctrl-C can come while the wait holds the lock of the Event, and then
    # set() would wait for this lock for ever.
    stop = []
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.append(name))
    with server:
        host, port = server.server_address[:2]
        print("Recording. Set the base URL of your application to http://%s:%d%s"
              % (host, port, upstream.path.rstrip("/")), file=sys.stderr)
        if not host.startswith("127."):
            print("Warning: other machines can reach this address. Their calls go to your "
                  "server and into the recording.", file=sys.stderr)
        print("The recording holds every prompt and answer. Keep it private. Stop with Ctrl-C.",
              file=sys.stderr, flush=True)
        thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        thread.start()
        while not stop:
            time.sleep(0.2)
        server.shutdown()
    return server.finish(), args


def _command(args, report):
    if not __package__:
        words = ["python3", str(Path(__file__).resolve().with_name("replay.py"))]
    elif shutil.which("llm-cachecheck-replay"):
        words = ["llm-cachecheck-replay"]
    else:       # started by its path, from an environment that is not active
        words = [sys.executable, "-m", "llm_cachecheck.replay"]
    path = os.path.abspath(os.path.join(args.out, report["file"]))
    words += ["import", path, "--expected", str(report["calls"]), "--target", "2",
              "--out", os.path.splitext(path)[0] + "-plan.json"]
    if args.history:
        words += ["--history", args.history]
    return " ".join(map(shlex.quote, words))


def main(argv=None):
    commands = []
    try:
        result, args = _cli(argv)
        commands = [_command(args, r) for r in result["sessions"] if "file" in r]
    except replay.InvalidReplay as error:
        result = dict(status="refused", exit_code=2, reason=str(error))
    except OSError:
        result = dict(status="refused", exit_code=2, reason="file_error")
    result.update(schema_version=1, tool_version=__version__)
    print(json.dumps(result, sort_keys=True))
    for command in commands:
        print("Next: " + command)
    if commands:
        print("Set --target to the first request after the restart you want to test.")
    if result["exit_code"] and "sessions" in result:
        print('For the reasons see "Which calls are used" in reference/RECORD.md. '
              'REPLAY.md says what the import check accepts. '
              'Both files are in the CacheCheck repository.')
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
