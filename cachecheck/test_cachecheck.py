"""Tests for cachecheck against a fake OpenAI-compatible server.

Run: python -m unittest test_cachecheck   (from this folder)
"""

import argparse
import hashlib
import io
import json
import os
import socket
import stat
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import cachecheck
from examples import replay as demo

# Realistic sizes: the hit check of the non-llamacpp modes allows a
# shortfall of 64 tokens, but a hit must always reach past the P1 prompt tokens.
P1, C1, P2 = 60, 40, 110


class FakeServer:
    """Answers deterministically; the options below change its behaviour.

    diverge:           cache-hit turn-2 answers differ from recomputed ones
    diverge_reasoning: as diverge, but only in the reasoning text
    flaky_cache:       cache-path answers change on every call
    telemetry:         report cached tokens
    style:             "timings" (llama.cpp) or "usage" (vLLM)
    short_hit:         the cache hit stops at the turn-1 prompt
    leak:              the recompute path reports cached tokens
    reasoning_only:    answers have reasoning text and empty content
    fail:              every chat request returns HTTP 500
    slots:             total_slots reported by /props
    salted:            a hit needs a cache_salt seen earlier (two-servers)
    ignore_salt:       with salted, every turn-2 request hits, whatever
                       its salt (a server that drops cache_salt)
    never_hit:         no request ever hits (a server with caching off that
                       still accepts cache_salt), cached tokens 0
    completion:        completion tokens reported for every answer
    shortfall:         tokens a hit falls short by (block-sized caches)
    """

    def __init__(self, diverge=False, diverge_reasoning=False,
                 flaky_cache=False, telemetry=True, style="timings",
                 short_hit=False, leak=False, reasoning_only=False,
                 fail=False, slots=1, salted=False, ignore_salt=False,
                 never_hit=False, completion=C1, shortfall=0):
        self.__dict__.update(locals())
        self.calls, self.counter, self.salts = [], 0, set()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, code, payload):
                out = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_GET(self):
                if outer.slots is None:
                    self.reply(404, {"error": "no props"})
                else:
                    self.reply(200, {"total_slots": outer.slots,
                                     "build_info": "b-fake"})

            def do_POST(self):
                body = json.loads(self.rfile.read(
                    int(self.headers["Content-Length"])))
                outer.calls.append(body)
                if outer.fail:
                    self.reply(500, {"error": "exceeds context size"})
                    return
                self.reply(200, outer.answer(body))

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.httpd.server_port
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    # Answers any fake server has given. A request is a turn 2 when it
    # extends one of them, so a turn 1 may carry its own earlier turns.
    produced = set()

    def answer(self, body):
        msgs = body["messages"]
        turn2 = (len(msgs) > 2 and msgs[-2]["role"] == "assistant"
                 and msgs[-2]["content"] in FakeServer.produced)
        salt = body.get("cache_salt")
        if self.never_hit:
            hit = False
        elif self.salted and self.ignore_salt:
            hit = turn2
        elif self.salted:
            hit = turn2 and salt is not None and salt in self.salts
            if salt is not None:
                self.salts.add(salt)
        else:
            hit = turn2 and body.get("cache_prompt") is True
        text = "answer to: " + msgs[-1]["content"]
        reasoning = ""
        if hit and self.diverge:
            text += " (cache path)"
        if hit and self.diverge_reasoning:
            reasoning = "cache thoughts"
        if hit and self.flaky_cache:
            self.counter += 1
            text += " #%d" % self.counter
        if self.reasoning_only:
            reasoning, text = "thinking about " + text, ""
        if not turn2:
            FakeServer.produced.add(text)
        cached = 0
        if hit:
            full = P1 + self.completion - 1
            cached = P1 if self.short_hit else full - self.shortfall
        elif turn2 and self.leak:
            cached = 7
        data = {"choices": [{"message": {"content": text,
                                         "reasoning_content": reasoning},
                             "finish_reason": "stop"}]}
        usage = {"prompt_tokens": P2 if turn2 else P1,
                 "completion_tokens": self.completion}
        if self.telemetry and self.style == "usage":
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        if self.telemetry and self.style == "timings":
            data["timings"] = {"cache_n": cached}
        data["usage"] = usage
        return data

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class ErrorResponses(unittest.TestCase):
    def test_close_http_error_and_read_only_the_diagnostic_prefix(self):
        class Body(io.BytesIO):
            def read(self, size=-1):
                self.requested = size
                return super().read(size)

        reply = Body(b"x" * 300 + b"private tail")
        error = cachecheck.urllib.error.HTTPError("http://localhost/", 404, "missing", {}, reply)
        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(cachecheck.RequestError) as problem:
                cachecheck.http_json("http://localhost/")
        self.assertEqual(str(problem.exception), "HTTP 404: " + "x" * 300)
        self.assertTrue(reply.closed)
        self.assertEqual(reply.requested, 300)

    def test_close_interrupted_http_error_and_preserve_the_transport_failure(self):
        class Body(io.BytesIO):
            def read(self, size=-1):
                raise OSError("incomplete error body")

        reply = Body()
        error = cachecheck.urllib.error.HTTPError("http://localhost/", 401, "unauthorized", {}, reply)
        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(OSError, "^incomplete error body"):
                cachecheck.http_json("http://localhost/")
        self.assertTrue(reply.closed)


class CacheCheckTests(unittest.TestCase):
    def setUp(self):
        self.servers = []
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        for s in self.servers:
            s.close()
        self.tmp.cleanup()

    def server(self, **kw):
        s = FakeServer(**kw)
        self.servers.append(s)
        return s

    def run_tool(self, server, *extra, n="3"):
        out = os.path.join(self.tmp.name, "sub", "r.json")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cachecheck.main(["--base-url", server.url, "--n", n,
                                    "--out", out, "--timeout", "10"]
                                   + list(extra))
        with open(out) as fh:
            report = json.load(fh)
        return code, report, buf.getvalue()

    def test_empty_comparison_does_not_confirm_reuse(self):
        for options in ({"never_hit": True}, {"short_hit": True},
                        {"telemetry": False}, {"fail": True}, {"leak": True}):
            with self.subTest(options=options):
                code, report, out = self.run_tool(self.server(**options), n="1")
                summary = report["summary"]
                self.assertEqual((code, summary["probes_valid"]), (2, 0))
                self.assertEqual(summary["hit_check"], "on")
                self.assertEqual(summary["cache_use"], "not confirmed")
                self.assertIn("Inconclusive: no valid comparisons.", out)
                self.assertNotIn("0 of 0 answers changed", out)

    def test_reuse_still_confirmed_for_the_valid_subset(self):
        server = self.server()
        respond = server.answer

        def one_short_path(body):
            server.short_hit = len(server.calls) <= 6
            return respond(body)

        server.answer = one_short_path
        code, report, out = self.run_tool(server, n="2")
        summary = report["summary"]
        self.assertEqual((code, summary["probes_valid"]), (2, 1))
        self.assertEqual(summary["cache_use"], "confirmed")
        self.assertIn("0 of 1 answers changed", out)

    def test_no_divergence(self):
        code, report, out = self.run_tool(self.server())
        self.assertEqual(code, 0)
        self.assertEqual(report["summary"]["probes_valid"], 3)
        self.assertEqual(report["summary"]["probes_diverged"], 0)
        self.assertIn("0 of 3 answers changed with the cache on.", out)
        self.assertNotIn("Cache off", out)
        self.assertEqual(report["server_props"]["build_info"], "b-fake")

    def test_divergence_detected(self):
        code, report, out = self.run_tool(self.server(diverge=True))
        self.assertEqual(code, 1)
        s = report["summary"]
        self.assertEqual((s["probes_valid"], s["probes_diverged"]), (3, 3))
        p = report["probes"][0]
        self.assertEqual(p["first_difference_char"],
                         len(p["recompute_path"][0]["content"]))
        self.assertIn("DIFFERENT (from character", out)
        self.assertIn("3 of 3 answers changed with the cache on.", out)
        self.assertIn("two answers (probe 1)", out)
        self.assertEqual((out.count("  Cache off  "), out.count("  Cache on   ")), (1, 1))

    def test_answers_to_your_own_conversations_are_never_shown(self):
        path = os.path.join(self.tmp.name, "own.jsonl")
        with open(path, "w") as fh:
            fh.write('{"turn1": "PRIVATE one", "turn2": "PRIVATE two"}\n')
        code, _, out = self.run_tool(self.server(diverge=True), "--probes", path, n="1")
        self.assertEqual(code, 1)
        self.assertIn("1 of 1 answers changed with the cache on.", out)
        for word in ("PRIVATE", "Cache off", "two answers"):
            self.assertNotIn(word, out)

    def test_a_shown_answer_fits_any_terminal(self):
        def row(text):
            return {"first_difference_char": 5, "recompute_path": [{"content": text}],
                    "cache_path": [{"content": text[::-1]}]}

        for encoding in ("ascii", "cp1252", "utf-8"):
            raw = io.BytesIO()
            with redirect_stdout(io.TextIOWrapper(raw, encoding=encoding, newline="")) as screen:
                cachecheck.show_change("why", row("a\x1b[2J\u4f60\u597d" + "x" * 5000 + "\ud800 end"))
                screen.flush()
            text = raw.getvalue().decode(encoding)
            self.assertNotIn("\x1b", text)
            self.assertLess(len(text), 1500)
            self.assertLess(max(map(len, text.splitlines())), 90)

    def test_no_server_at_the_address_stops_at_once(self):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            url = "http://127.0.0.1:%d" % free.getsockname()[1]
        path, buf = os.path.join(self.tmp.name, "r.json"), io.StringIO()
        with redirect_stdout(buf):
            code = cachecheck.main(["--base-url", url, "--out", path])
        self.assertEqual((code, os.path.exists(path)), (2, False))
        self.assertEqual(buf.getvalue().splitlines(), ["No server answers at this address. Start it, or check --base-url."])

    def test_result_block_is_printed_and_safe_to_share(self):
        server = self.server(diverge=True)
        code, report, out = self.run_tool(server)
        self.assertIn("---- llm-cachecheck result ----", out)
        self.assertIn("engine build: b-fake", out)
        self.assertIn("probes: 3 planned, 3 valid, 3 differed", out)
        self.assertIn(cachecheck.SHARE_URL, out)
        block = out.split("---- llm-cachecheck result ----")[1]
        self.assertNotIn(server.url, block)

    def test_divergence_in_reasoning_only(self):
        code, report, out = self.run_tool(self.server(diverge_reasoning=True))
        self.assertEqual(code, 1)
        self.assertTrue(report["probes"][0]["reasoning_differs"])
        self.assertIn("in the reasoning text", out)

    def test_usage_style_telemetry(self):
        code, report, _ = self.run_tool(self.server(diverge=True,
                                                    style="usage"))
        self.assertEqual(code, 1)
        self.assertEqual(report["summary"]["probes_valid"], 3)

    def test_unrepeatable_path_is_inconclusive(self):
        code, report, out = self.run_tool(self.server(diverge=True,
                                                      flaky_cache=True))
        self.assertEqual(code, 2)
        s = report["summary"]
        self.assertEqual((s["probes_valid"], s["probes_diverged"]), (0, 0))
        self.assertEqual(s["inconclusive_reasons"]["cache path did not repeat"],
                         3)
        self.assertIn("--cache-ram 0", out)

    def test_short_cache_hit_cannot_pass_as_same(self):
        # A hit that stops at the turn-1 prompt says nothing about the KV of
        # the generated answer, so "same" must not be reported as a pass.
        code, report, out = self.run_tool(self.server(short_hit=True))
        self.assertEqual(code, 2)
        self.assertEqual(report["summary"]["probes_valid"], 0)
        self.assertIn("cache hit too short: 3", out)

    def test_no_cache_hit_at_all_cannot_pass_as_same(self):
        # A server that ignores cache_prompt looks identical on both paths.
        srv = self.server(salted=True)
        code, report, _ = self.run_tool(srv)
        self.assertEqual(code, 2)
        self.assertEqual(report["summary"]["probes_valid"], 0)

    def test_recompute_leak_is_inconclusive(self):
        code, report, _ = self.run_tool(self.server(leak=True))
        self.assertEqual(code, 2)
        self.assertIn("recompute path reused 7 cached tokens",
                      report["probes"][0]["problems"])

    def test_no_telemetry_is_inconclusive(self):
        code, report, out = self.run_tool(self.server(telemetry=False))
        self.assertEqual(code, 2)
        self.assertEqual(report["summary"]["probes_valid"], 0)
        self.assertIn("cache hit not confirmed", out)

    def test_skip_hit_check(self):
        code, report, out = self.run_tool(self.server(telemetry=False),
                                          "--skip-hit-check")
        self.assertEqual(code, 0)
        self.assertEqual(report["summary"]["hit_check"], "skipped")
        self.assertIn("assumed, not confirmed", out)

    def test_reasoning_only_answers_are_inconclusive(self):
        code, report, _ = self.run_tool(self.server(reasoning_only=True))
        self.assertEqual(code, 2)
        self.assertTrue(any("empty answer" in p
                            for p in report["probes"][0]["problems"]))

    def test_request_shapes_llamacpp(self):
        srv = self.server()
        self.run_tool(srv, n="1")
        flags = [(len(c["messages"]), c.get("cache_prompt"))
                 for c in srv.calls]
        # turn 1 fresh, turn 2 cached, twice; then turn 2 recomputed twice
        self.assertEqual(flags, [(1, False), (3, True), (1, False), (3, True),
                                 (3, False), (3, False)])
        for c in srv.calls:
            self.assertEqual(c["temperature"], 0)
            self.assertNotIn("cache_salt", c)
        self.assertEqual(srv.calls[1]["messages"][1]["role"], "assistant")

    def test_two_servers_mode(self):
        cached = self.server(diverge=True, salted=True, style="usage")
        plain = self.server(salted=True, style="usage")
        code, report, _ = self.run_tool(
            cached, "--mode", "two-servers", "--nocache-url", plain.url,
            "--model", "m", n="1")
        self.assertEqual(code, 1)
        self.assertEqual(report["summary"]["probes_valid"], 1)
        self.assertTrue(all("cache_prompt" not in c
                            for c in cached.calls + plain.calls))
        # each iteration has its own salt, shared by its two turns
        salts = [c["cache_salt"] for c in cached.calls]
        self.assertEqual(salts[0], salts[1])
        self.assertEqual(salts[2], salts[3])
        self.assertNotEqual(salts[0], salts[2])
        self.assertTrue(all("cache_salt" not in c for c in plain.calls))
        self.assertEqual(len(plain.calls), 2)
        self.assertTrue(all(c["model"] == "m" for c in plain.calls))

    def test_block_sized_hit_passes_in_two_servers_mode(self):
        # Block-sized caches stop short of the last full block. The default
        # tolerance of 64 accepts that; a tolerance of 0 does not.
        cached = self.server(salted=True, style="usage", shortfall=10)
        plain = self.server(salted=True, style="usage")
        args = ["--mode", "two-servers", "--nocache-url", plain.url]
        self.assertEqual(self.run_tool(cached, *args, n="1")[0], 0)
        strict = args + ["--hit-tolerance", "0"]
        self.assertEqual(self.run_tool(cached, *strict, n="1")[0], 2)

    def test_a_vllm_block_of_64_tokens_passes_by_default(self):
        # vLLM 0.34.0 raised its default block from 16 to 64 tokens, so a good
        # hit can fall 63 tokens short. A missing second block must still fail.
        for shortfall, want in ((63, 0), (64, 0), (65, 2), (127, 2)):
            srv = self.server(salted=True, style="usage", completion=100, shortfall=shortfall)
            self.assertEqual(self.run_tool(srv, "--mode", "one-server", n="1")[0], want, shortfall)

    def test_one_server_mode(self):
        srv = self.server(diverge=True, salted=True, style="usage")
        code, report, out = self.run_tool(
            srv, "--mode", "one-server", "--model", "m", n="1")
        self.assertEqual(code, 1)
        self.assertEqual(report["summary"]["probes_valid"], 1)
        self.assertEqual(report["mode"], "one-server")
        self.assertIn("mode: one-server", out)
        # 4 cache-path requests, then 2 recompute requests, all to one
        # server, none with cache_prompt
        self.assertEqual([len(c["messages"]) for c in srv.calls],
                         [1, 3, 1, 3, 3, 3])
        self.assertTrue(all("cache_prompt" not in c for c in srv.calls))
        self.assertTrue(all(c["model"] == "m" for c in srv.calls))
        salts = [c["cache_salt"] for c in srv.calls]
        self.assertEqual(salts[0], salts[1])
        self.assertEqual(salts[2], salts[3])
        # each recompute request has a salt no earlier request used
        self.assertNotIn(salts[4], salts[:4])
        self.assertNotIn(salts[5], salts[:5])
        self.assertEqual(srv.calls[4]["messages"], srv.calls[1]["messages"])
        self.assertEqual(report["probes"][0]["recompute_cached_tokens"],
                         [0, 0])

    def test_one_server_mode_no_divergence(self):
        srv = self.server(salted=True, style="usage")
        code, report, _ = self.run_tool(srv, "--mode", "one-server")
        self.assertEqual(code, 0)
        self.assertEqual(report["summary"]["probes_valid"], 3)

    def test_one_server_salts_are_fresh_across_runs(self):
        srv = self.server(salted=True, style="usage")
        self.run_tool(srv, "--mode", "one-server", n="1")
        first = [c["cache_salt"] for c in srv.calls]
        self.run_tool(srv, "--mode", "one-server", n="1")
        second = [c["cache_salt"] for c in srv.calls[len(first):]]
        self.assertFalse(set(first) & set(second))
        # the second run found nothing left by the first
        self.assertEqual(self.run_tool(srv, "--mode", "one-server",
                                       n="1")[0], 0)

    def test_one_server_mode_server_that_ignores_salt(self):
        # A server that drops cache_salt serves the recompute request from
        # the cache, so it must not pass as a valid "same".
        srv = self.server(salted=True, ignore_salt=True, style="usage")
        code, report, out = self.run_tool(srv, "--mode", "one-server")
        self.assertEqual(code, 2)
        self.assertEqual(report["summary"]["probes_valid"], 0)
        self.assertIn("seems to ignore cache_salt", out)

    def test_one_server_mode_needs_telemetry(self):
        srv = self.server(salted=True, style="usage", telemetry=False)
        code, report, _ = self.run_tool(srv, "--mode", "one-server")
        self.assertEqual(code, 2)
        self.assertTrue(any("recompute path not confirmed" in p
                            for p in report["probes"][0]["problems"]))

    def write(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def test_probe_file_short_form(self):
        path = self.write("p.jsonl",
                          '{"id": "a1", "turn1": "Q one", "turn2": "F one"}\n'
                          '\n'
                          '{"turn1": "Q two", "turn2": "F two"}\n')
        srv = self.server(diverge=True)
        out = os.path.join(self.tmp.name, "r.json")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cachecheck.main(["--base-url", srv.url, "--probes", path,
                                    "--out", out, "--timeout", "10"])
        with open(out) as fh:
            report = json.load(fh)
        self.assertEqual(code, 1)
        self.assertEqual(report["summary"]["probes_planned"], 2)
        self.assertEqual(len(srv.calls), 12)
        self.assertEqual(srv.calls[0]["messages"],
                         [{"role": "user", "content": "Q one"}])
        self.assertEqual(srv.calls[1]["messages"][2],
                         {"role": "user", "content": "F one"})
        self.assertEqual([p["probe_id"] for p in report["probes"]],
                         ["a1", None])
        self.assertEqual(report["probe_set"], "own file")
        with open(path, "rb") as fh:
            import hashlib
            self.assertEqual(report["probe_file_sha256"],
                             hashlib.sha256(fh.read()).hexdigest())
        printed = buf.getvalue()
        self.assertIn("keep it private", printed)
        block = printed.split("---- llm-cachecheck result ----")[1]
        self.assertIn("probe set: own file", block)
        for text in ("Q one", "F one", "Q two", "a1"):
            self.assertNotIn(text, block)

    def test_probe_file_full_form_keeps_system_prompt(self):
        path = self.write("p.jsonl", json.dumps({
            "messages": [{"role": "system", "content": "Be brief."},
                         {"role": "user", "content": "Hi"},
                         {"role": "assistant", "content": "Hello."},
                         {"role": "user", "content": "Q"}],
            "followup": "F"}) + "\n")
        srv = self.server()
        code, report, _ = self.run_tool(srv, "--probes", path, n="1")
        self.assertEqual(code, 0)
        self.assertEqual([m["role"] for m in srv.calls[0]["messages"]],
                         ["system", "user", "assistant", "user"])
        turn2 = srv.calls[1]["messages"]
        self.assertEqual([m["role"] for m in turn2],
                         ["system", "user", "assistant", "user",
                          "assistant", "user"])
        self.assertEqual(turn2[-1]["content"], "F")
        self.assertEqual(srv.calls[4]["messages"], turn2)

    def test_probe_file_json_array_and_bom(self):
        path = self.write("p.json", "﻿" + json.dumps(
            [{"turn1": "A", "turn2": "B"}, {"turn1": "C", "turn2": "D"}]))
        probes, _ = cachecheck.load_probes(path)
        self.assertEqual([p["followup"] for p in probes], ["B", "D"])

    def test_probe_file_n_limit(self):
        path = self.write("p.jsonl", '{"turn1": "A", "turn2": "B"}\n')
        srv = self.server()
        self.assertEqual(self.run_tool(srv, "--probes", path, n="1")[0], 0)
        with self.assertRaises(SystemExit):
            with redirect_stdout(io.StringIO()), \
                    redirect_stderr(io.StringIO()):
                cachecheck.main(["--base-url", srv.url, "--probes", path,
                                 "--n", "2"])

    def test_probe_message_fields_cannot_silently_disappear(self):
        for field in ("name", "reasoning", "tool_calls"):
            history = [{"role": "user", "content": "A"},
                       {"role": "assistant", "content": "B", field: "extra"},
                       {"role": "user", "content": "C"}]
            with self.subTest(field=field), self.assertRaisesRegex(
                    cachecheck.ProbeFileError, "messages support only"):
                cachecheck.parse_probe({"messages": history, "followup": "D"}, "probe")

    def test_probe_file_errors(self):
        good = '{"turn1": "A", "turn2": "B"}\n'
        bad = {
            "line 2: unknown key": good + '{"turn1": "A", "follow_up": "B"}',
            "line 1: give either": '{"turn1": "A", "followup": "B"}',
            "last message must": json.dumps({
                "messages": [{"role": "user", "content": "A"},
                             {"role": "assistant", "content": "B"}],
                "followup": "C"}),
            "text \"content\"": json.dumps({
                "messages": [{"role": "user",
                              "content": [{"type": "text", "text": "A"}]}],
                "followup": "C"}),
            "\"turn2\" must be": '{"turn1": "A", "turn2": "  "}',
            "line 2: not valid JSON": good + "{oops",
            "holds no conversations": "\n\n",
            "\"id\" must be": '{"turn1": "A", "turn2": "B", "id": [1]}',
            "a whole number": '{"turn1": "A", "turn2": "B", "id": 1.5}',
            "or a whole number": '{"turn1": "A", "turn2": "B", "id": true}',
            "non-empty \"content\"": json.dumps({
                "messages": [{"role": "user", "content": " "}],
                "followup": "C"}),
            "expected a JSON object": "[1, 2]",
        }
        for expected, text in bad.items():
            path = self.write("bad.jsonl", text)
            err = io.StringIO()
            with self.assertRaises(SystemExit, msg=expected):
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    cachecheck.main(["--base-url", "http://x",
                                     "--probes", path])
            self.assertIn(expected, err.getvalue())
        err = io.StringIO()
        with self.assertRaises(SystemExit):
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                cachecheck.main(["--base-url", "http://x", "--probes",
                                 os.path.join(self.tmp.name, "missing")])
        self.assertIn("cannot read --probes file", err.getvalue())

    def test_probe_file_unicode_separators_and_crlf(self):
        # U+2028 and U+0085 may sit unescaped inside a JSON string; only
        # "\n" ends a line. CRLF files work too.
        line = json.dumps({"turn1": "A B\u0085C", "turn2": "D"},
                          ensure_ascii=False)
        path = self.write("u.jsonl", line + "\r\n" + line + "\r\n")
        probes, _ = cachecheck.load_probes(path)
        self.assertEqual(len(probes), 2)
        self.assertEqual(probes[0]["messages"][0]["content"], "A B\u0085C")
        # old Mac line endings (CR only)
        with open(path, "wb") as fh:
            fh.write(b'{"turn1": "A", "turn2": "B"}\r{"turn1": "C", '
                     b'"turn2": "D"}\r')
        self.assertEqual(len(cachecheck.load_probes(path)[0]), 2)

    def test_example_file_parses(self):
        # The README links this file, so a release must ship it.
        here = os.path.dirname(os.path.abspath(__file__))
        probes, _ = cachecheck.load_probes(
            os.path.join(here, "examples", "conversations_example.jsonl"))
        self.assertEqual([p["id"] for p in probes], ["returns-1", "sql-1"])
        self.assertEqual(probes[1]["messages"][0]["role"], "system")

    def test_failed_request_with_own_file_warns_before_sharing(self):
        path = self.write("p.jsonl", '{"turn1": "secret", "turn2": "B"}\n')
        code, _, out = self.run_tool(self.server(fail=True), "--probes",
                                     path, n="1")
        self.assertEqual(code, 2)
        self.assertIn("share only the result block", out)

    def test_server_with_caching_off_cannot_pass(self):
        # A server that accepts cache_salt but never hits (caching off):
        # the cache path must not pass as a cache hit, in either mode.
        srv = self.server(salted=True, never_hit=True, style="usage")
        code, report, out = self.run_tool(srv, "--mode", "one-server")
        self.assertEqual((code, report["summary"]["probes_valid"]), (2, 0))
        self.assertIn("cache hit too short: 3", out)
        plain = self.server(salted=True, style="usage")
        code, report, _ = self.run_tool(
            srv, "--mode", "two-servers", "--nocache-url", plain.url)
        self.assertEqual((code, report["summary"]["probes_valid"]), (2, 0))

    def test_hit_must_reach_past_the_turn1_prompt(self):
        # A short answer with a full hit is fine: the hit reaches into it.
        srv = self.server(salted=True, style="usage", completion=20)
        self.assertEqual(self.run_tool(srv, "--mode", "one-server")[0], 0)
        # A short answer whose hit stops at the prompt cannot be confirmed.
        srv = self.server(salted=True, style="usage", completion=20,
                          short_hit=True)
        code, report, out = self.run_tool(srv, "--mode", "one-server")
        self.assertEqual((code, report["summary"]["probes_valid"]), (2, 0))
        self.assertIn("turn-1 answer too short to confirm the cache hit: 3",
                      out)
        self.assertIn("Ask for longer turn-1 answers", out)

    def test_hit_check_boundaries(self):
        # Hits of p1 + c1 - 1 - shortfall tokens, tolerance 64 (one-server).
        def code(completion, shortfall):
            srv = self.server(salted=True, style="usage",
                              completion=completion, shortfall=shortfall)
            return self.run_tool(srv, "--mode", "one-server", n="1")[0]
        self.assertEqual(code(66, 64), 0)   # hit ends 1 token into answer
        self.assertEqual(code(66, 65), 2)   # hit stops at the prompt
        self.assertEqual(code(65, 64), 2)   # hit stops at the prompt
        self.assertEqual(code(110, 64), 0)  # long answer, shortfall 64 ok
        self.assertEqual(code(110, 65), 2)  # shortfall beyond tolerance
        # llama.cpp mode, tolerance 1: a 2-token answer needs a full hit
        self.assertEqual(self.run_tool(self.server(completion=2), n="1")[0], 0)
        self.assertEqual(self.run_tool(self.server(completion=2,
                                                   shortfall=1), n="1")[0], 2)
        h = cachecheck.hit_check
        t1 = {"prompt_tokens": 12, "completion_tokens": 9}
        self.assertFalse(h(t1, {"cached_tokens": 0}, 32)[0])
        self.assertFalse(h(t1, {"cached_tokens": 12}, 32)[0])
        self.assertTrue(h(t1, {"cached_tokens": 13}, 32)[0])

    def test_builtin_probes_unchanged(self):
        probes = cachecheck.builtin_probes()
        self.assertEqual(len(probes), 20)
        self.assertEqual(probes[0]["messages"],
                         [{"role": "user", "content": cachecheck.PROBES[0][0]}])
        self.assertEqual(probes[0]["followup"], cachecheck.PROBES[0][1])

    def test_release_has_no_unfilled_placeholders(self):
        # The one-server mode is described only after its GPU validation.
        # Until then the docs carry <<FILL markers, and this test keeps a
        # release tag from publishing them.
        here = os.path.dirname(os.path.abspath(__file__))
        for name in ("cachecheck.py", "README.md"):
            path = os.path.join(here, name)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    found = "<<" + "FILL" in fh.read()
                self.assertFalse(found, "unfilled <<" + "FILL marker in "
                                 + name)

    def test_demo_talks_to_people_and_gives_json_to_scripts(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        for screen, args, words in ((Terminal(), [], True), (Terminal(), ["--json"], False),
                                    (io.StringIO(), [], False)):
            with redirect_stdout(screen):
                demo.main(args)
            text = screen.getvalue()
            if words:
                self.assertIn("Prompt caching changed 3 of 20 answers.", text)
                self.assertIn("using the `YEAR(created_at)` function", text)
                self.assertLess(max(map(len, text.splitlines())), 90)
            else:
                self.assertEqual(json.loads(text)["report"]["summary"]["probes_diverged"], 3)

    def test_slot_warning(self):
        _, _, out = self.run_tool(self.server(slots=4), n="1")
        self.assertIn("server has 4 slots", out)
        _, _, out = self.run_tool(self.server(slots=1), n="1")
        self.assertNotIn("slots.", out)

    def test_server_error_is_inconclusive_and_shows_body(self):
        code, report, out = self.run_tool(self.server(fail=True), n="2")
        self.assertEqual(code, 2)
        self.assertEqual(report["summary"]["probes_failed"], 2)
        self.assertIn("exceeds context size", out)

    def test_divergence_wins_over_a_failed_request(self):
        srv = self.server(diverge=True)
        real = cachecheck.post_chat
        calls = {"n": 0}

        def flaky(*a, **kw):
            calls["n"] += 1
            if calls["n"] == 7:  # first request of probe 2
                raise cachecheck.RequestError("boom")
            return real(*a, **kw)

        cachecheck.post_chat = flaky
        try:
            code, report, _ = self.run_tool(srv, n="3")
        finally:
            cachecheck.post_chat = real
        self.assertEqual(code, 1)
        self.assertEqual(report["summary"]["probes_failed"], 1)

    def test_too_few_valid_probes_is_inconclusive(self):
        srv = self.server()
        real = cachecheck.run_probe

        def partly_bad(probe, index, args, nonce):
            r = real(probe, index, args, nonce)
            if index > 1:
                r["valid"], r["problems"] = False, ["cache path did not repeat"]
            return r

        cachecheck.run_probe = partly_bad
        try:
            code, _, _ = self.run_tool(srv, n="3")
        finally:
            cachecheck.run_probe = real
        self.assertEqual(code, 2)

    def test_api_key_not_taken_from_openai_env(self):
        old = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "secret"
        seen = []
        real = cachecheck.http_json

        def spy(url, body=None, api_key=None, timeout=300):
            seen.append(api_key)
            return real(url, body, api_key, timeout)

        cachecheck.http_json = spy
        try:
            self.run_tool(self.server(), n="1")
        finally:
            cachecheck.http_json = real
            if old is None:
                del os.environ["OPENAI_API_KEY"]
            else:
                os.environ["OPENAI_API_KEY"] = old
        self.assertNotIn("secret", seen)

    def test_first_difference(self):
        f = cachecheck.first_difference
        self.assertIsNone(f("abc", "abc"))
        self.assertEqual(f("abc", "abd"), 2)
        self.assertEqual(f("ab", "abc"), 2)

    def test_argument_errors(self):
        for argv in (["--base-url", "http://x", "--mode", "two-servers"],
                     ["--base-url", "http://x", "--n", "0"],
                     ["--base-url", "http://x", "--n", "999"],
                     ["--base-url", "http://x", "--out", "-"],
                     ["--base-url", "http://x", "--mode", "one-server",
                      "--nocache-url", "http://y"],
                     ["--base-url", "http://x", "--mode", "one-server",
                      "--skip-hit-check"],
                     ["--base-url", "http://x", "--nocache-url", "http://y"]):
            with self.assertRaises(SystemExit):
                with redirect_stdout(io.StringIO()), \
                        redirect_stderr(io.StringIO()):
                    cachecheck.main(argv)


class ShareOnlyTests(unittest.TestCase):
    """Exercise the CLI using synthetic server replies, without a socket."""

    secret = "PRIVATE-MARKER"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name
        self.calls = 0
        self.slots = 1
        self.diverge = False
        self.output = os.path.join(self.folder, self.secret + ".json")

    def reply(self, url, body, *args):
        if body is None:
            return {"build_info": self.secret, "total_slots": self.slots,
                    "model_path": self.secret}
        # Every probe has two warm pairs followed by two cold requests.
        self.calls += 1
        hit = self.calls % 6 in (2, 4)
        text = self.secret + ("!" if hit and self.diverge else "")
        return {"usage": {"prompt_tokens": P1 if len(body["messages"]) == 1 else P2,
                          "completion_tokens": C1,
                          "prompt_tokens_details": {"cached_tokens": P1 + C1 - 1 if hit else 0}},
                "choices": [{"message": {"content": text, "reasoning": self.secret},
                             "finish_reason": "stop"}],
                "system_fingerprint": self.secret}

    def invoke(self, *options, responder=None):
        args = ["--share-only", "--base-url", "https://" + self.secret,
                "--model", self.secret, "--api-key", self.secret]
        if not any(arg.split("=")[0] == "--n" for arg in options):
            args.extend(["--n", "1"])
        args.extend(options)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), \
                patch.object(cachecheck, "http_json", responder or self.reply):
            try:
                code = cachecheck.main(args)
            except SystemExit as e:
                code = e.code
        for stream in [out.getvalue(), err.getvalue()]:
            self.assertNotIn(self.secret, stream)
            self.assertNotIn("://", stream)
        return code, json.loads(out.getvalue()) if out.getvalue() else None

    def test_conflicting_probe_options_stop_before_requests_or_output(self):
        prompts = os.path.join(self.folder, self.secret + ".jsonl")
        with open(prompts, "w") as fh:
            json.dump({"turn1": "one", "turn2": "two"}, fh)
        for options in (("--n", "2", "--n=1"),
                        ("--probes", "other.jsonl", "--probes", prompts)):
            with self.subTest(option=options[0]):
                with patch.object(cachecheck, "load_probes", wraps=cachecheck.load_probes) as load:
                    self.assertEqual(self.invoke("--out", self.output, *options), (2, None))
                    load.assert_not_called()
                self.assertFalse(os.path.exists(self.output))
                self.assertEqual(self.calls, 0)
        self.assertEqual(self.invoke("--out", "-", "--n=1", "--n", "1",
                                     "--probes", prompts, "--probes", prompts)[0], 0)

    def test_custom_prompts_never_in_report(self):
        prompts = os.path.join(self.folder, "probes.jsonl")
        with open(prompts, "w") as fh:
            json.dump({"turn1": self.secret, "turn2": self.secret,
                       "id": self.secret}, fh)
        self.diverge = True
        code, report = self.invoke("--out", self.output, "--probes", prompts,
                                   "--hit-tolerance", "3")
        self.assertEqual(code, 1)
        self.assertEqual(report["outcome"], "divergence")
        self.assertEqual(report["tool_version"], cachecheck.__version__)
        self.assertEqual(report["hit_tolerance"], 3)
        self.assertEqual(report["summary"]["probes_verified"], 1)
        self.assertEqual(report["summary"]["probes_diverged"], 1)
        self.assertEqual(report["probe_set"], "custom")
        self.assertEqual(set(report), {"tool", "tool_version", "schema_version",
                         "hit_tolerance", "probe_set", "mode", "summary", "issues", "outcome"})
        with open(self.output) as fh:
            self.assertEqual(json.load(fh), report)
        self.assertEqual(len(os.listdir(self.folder)), 2)

    def test_default_file_exclusive_and_stdout_only(self):
        previous = os.getcwd()
        try:
            os.chdir(self.folder)
            self.assertEqual(self.invoke("--out", "-")[0], 0)
            self.assertEqual(os.listdir("."), [])
            code, report = self.invoke()
            self.assertEqual((code, report["outcome"]), (0, "no_difference_detected"))
            self.assertEqual(os.listdir("."), ["cachecheck_summary.json"])
            before = self.calls
            self.assertEqual(self.invoke(), (2, None))
            self.assertEqual(before, self.calls)
            with open("cachecheck_summary.json") as fh:
                self.assertEqual(json.load(fh), report)
        finally:
            os.chdir(previous)

    def test_share_server_modes(self):
        for mode, extra in [("one-server", []),
                            ("two-servers", ["--nocache-url", "https://other"])]:
            code, report = self.invoke("--out", "-", "--mode", mode, *extra)
            self.assertEqual((code, report["mode"], report["hit_tolerance"]), (0, mode, 64))
            self.assertIsNone(report["summary"]["multiple_slots"])

    def test_skip_and_multiple_slots(self):
        self.slots = 4
        code, report = self.invoke("--out", "-", "--skip-hit-check")
        self.assertEqual(code, 2)
        self.assertEqual(report["summary"]["probes_verified"], 0)
        self.assertEqual(report["summary"]["valid_coverage_percent"], 100)
        self.assertEqual(report["summary"]["verified_coverage_percent"], 0)
        self.assertEqual(set(report["issues"]), {"hit_check_skipped", "multiple_slots"})

    def test_response_ids_protect_repeats_and_all_probes(self):
        for first, repeated in ((1, 3), (2, 4), (5, 6), (2, 30)):
            def reply(url, body, *args):
                result = self.reply(url, body, *args)
                if body is not None:
                    result["id"] = self.secret + str(first if self.calls == repeated else self.calls)
                return result

            with self.subTest(first=first, repeated=repeated):
                self.calls = 0
                count = 5 if repeated == 30 else 1
                code, report = self.invoke("--out", "-", "--n", str(count), responder=reply)
                self.assertEqual(code, 2)
                self.assertIn("invalid_response_id", report["issues"])
                self.assertEqual(report["summary"]["probes_failed"], 1)
                self.assertEqual(report["summary"]["probes_verified"], count - 1)

    def test_malformed_or_intermittent_response_id(self):
        for value in ("", " spaced", "a\nb", True, 17, [], {}, None):
            def reply(url, body, *args):
                result = self.reply(url, body, *args)
                if body is not None:
                    result["id"] = value
                return result

            self.calls = 0
            self.assertEqual(self.invoke("--out", "-", responder=reply)[0], 2)
            self.assertEqual(self.calls, 1)
        for missing in (1, 6):
            def sometimes(url, body, *args):
                result = self.reply(url, body, *args)
                if body is not None and self.calls != missing:
                    result["id"] = self.secret + str(self.calls)
                return result

            self.calls = 0
            self.assertEqual(self.invoke("--out", "-", responder=sometimes)[0], 2)
            self.assertEqual(self.calls, max(2, missing))

    def test_response_ids_are_local_to_each_endpoint_and_run(self):
        # Both servers count from one, returning identical text throughout.
        def reply(url, body, *args):
            result = self.reply(url, body, *args)
            if body is not None and (self.calls <= 4 or not omit_cold):
                result["id"] = self.secret + str(self.calls if self.calls <= 4 else self.calls - 4)
            return result

        for omit_cold in (False, True):
            for cold, expected in (("https://other", 0), ("https://private-marker:444", 0),
                                   ("https://private-marker:443/", 2)):
                self.calls = 0
                code, report = self.invoke("--mode", "two-servers", "--nocache-url", cold,
                                           "--out", "-", responder=reply)
                self.assertEqual(code, expected)
                if expected:        # one server under two spellings is refused before the first request
                    self.assertEqual((report, self.calls), (None, 0))
                else:
                    self.assertNotIn("invalid_response_id", report["issues"])

    def test_failures_take_precedence(self):
        def fail_after_one(*args):
            if self.calls >= 6:
                raise cachecheck.RequestError(self.secret)
            return self.reply(*args)
        self.diverge = True
        code, report = self.invoke("--n", "20", "--out", "-", responder=fail_after_one)
        self.assertEqual((code, report["outcome"]), (2, "inconclusive"))
        s = report["summary"]
        self.assertEqual((s["probes_diverged"], s["probes_failed"],
                          s["probes_inconclusive"], s["valid_coverage_percent"]),
                         (1, 19, 0, 5))
        self.assertIn("request_failed", report["issues"])

    def test_telemetry_unknown_even_with_good_coverage(self):
        def missing(*args):
            data = self.reply(*args)
            if self.calls == 6:
                data["usage"]["prompt_tokens_details"]["cached_tokens"] = False
            return data
        code, report = self.invoke("--n", "5", "--out", "-", responder=missing)
        self.assertEqual(code, 2)
        self.assertEqual(report["issues"], ["telemetry_unknown"])
        s = report["summary"]
        self.assertEqual((s["probes_telemetry_unknown"], s["probes_inconclusive"],
                          s["probes_verified"], s["valid_coverage_percent"]), (1, 1, 4, 80))

    def test_invalid_counters_cannot_confirm_a_hit_or_miss(self):
        for invalid in (False, True, -1, 0.0, "0", [], {}, 111):
            usage = {"prompt_tokens": 110, "prompt_tokens_details": {"cached_tokens": invalid}}
            self.assertIsNone(cachecheck.cached_tokens({"usage": usage}))
            self.assertIsNone(cachecheck.cached_tokens({"usage": {"prompt_tokens": 110},
                                                       "timings": {"cache_n": invalid}}))
        for malformed in ({"usage": "bad"}, {"timings": 4},
                          {"usage": {"prompt_tokens_details": "bad"}}):
            self.assertIsNone(cachecheck.cached_tokens(malformed))

    def test_recompute_cache_reuse_blocks_a_clean_result(self):
        def leak(*args):
            data = self.reply(*args)
            if self.calls == 6:
                data["usage"]["prompt_tokens_details"]["cached_tokens"] = 7
            return data
        code, report = self.invoke("--n", "5", "--out", "-", responder=leak)
        self.assertEqual(code, 2)
        self.assertEqual(report["issues"], ["recompute_cache_reuse"])
        self.assertEqual(report["summary"]["probes_recompute_reuse"], 1)
        self.assertEqual(report["summary"]["probes_telemetry_unknown"], 0)

    def test_conflicting_counts_are_unknown_on_both_paths(self):
        for bad_call in (2, 6):
            def conflict(*args):
                data = self.reply(*args)
                if self.calls == bad_call:
                    data["timings"] = {"cache_n": 0 if bad_call == 2 else 7}
                return data
            self.calls = 0
            code, report = self.invoke("--out", "-", responder=conflict)
            self.assertEqual(code, 2)
            self.assertEqual(report["summary"]["probes_verified"], 0)
            self.assertEqual(report["summary"]["probes_telemetry_unknown"], 1)
        for n in (0, 8):
            counts = {"usage": {"prompt_tokens_details": {"cached_tokens": n}},
                      "timings": {"cache_n": n}}
            self.assertEqual(cachecheck.cached_tokens(counts), n)
            counts["timings"]["cache_n"] = False
            self.assertIsNone(cachecheck.cached_tokens(counts))

    def test_serving_identity_changes_within_and_across_probes(self):
        for field in ("model", "system_fingerprint"):
            for switch in (5, 25):
                def changed(*args):
                    answer = self.reply(*args)
                    answer[field] = self.secret + ("A" if self.calls < switch else "B")
                    return answer
                self.calls = 0
                self.diverge = True
                code, report = self.invoke("--out", "-", "--n", "5", "--mode", "two-servers",
                                           "--nocache-url", "http://cold", responder=changed)
                self.assertEqual(code, 2)
                self.assertIn("serving_identity_changed", report["issues"])
                # Even a change on probe 5 overrides earlier valid differences.
                self.assertEqual(report["summary"]["probes_verified"], 4 if switch == 25 else 0)

    def test_inconsistent_token_counts_and_warmup(self):
        for call, field, value in ((3, "prompt_tokens", P1+1), (5, "prompt_tokens", P2+1),
                                   (4, "completion_tokens", C1+1), (1, "cached_tokens", 1),
                                   (2, "cached_tokens", P1+C1+1), (6, "completion_tokens", 257)):
            def bad(*args):
                reply = self.reply(*args)
                if self.calls == call:
                    target = reply["usage"]
                    if field == "cached_tokens":
                        target = target["prompt_tokens_details"]
                    target[field] = value
                return reply
            self.calls = 0
            code, report = self.invoke("--out", "-", responder=bad)
            self.assertEqual(code, 2)
            self.assertIn("inconsistent_comparison", report["issues"])
            self.assertEqual(report["summary"]["probes_verified"], 0)

    def test_identity_presence_cannot_change_between_requests(self):
        for key in ("model", "system_fingerprint"):
            for only_at_end in (False, True):
                def reply(*args):
                    response = self.reply(*args)
                    if args[1] is not None:
                        response[key] = self.secret if (self.calls == 6) == only_at_end else None
                    return response
                self.calls = 0
                code, report = self.invoke("--out", "-", responder=reply)
                self.assertEqual(code, 2)
                self.assertIn("serving_identity_changed", report["issues"])

    def test_contradictions_in_successful_responses_are_not_matches(self):
        for update in (lambda r: r.update(error={"message": self.secret}),
                       lambda r: r["choices"][0].update(error=self.secret),
                       lambda r: r["choices"][0].update(index=1),
                       lambda r: r["choices"][0].update(delta={"content": self.secret}),
                       lambda r: r["choices"][0]["message"].update(role="user"),
                       lambda r: r["choices"][0]["message"].update(reasoning_content="other"),
                       lambda r: r["usage"].update(total_tokens=1)):
            def bad(*args):
                response = self.reply(*args)
                if self.calls == 2:
                    update(response)
                return response
            self.calls = 0
            code, report = self.invoke("--out", "-", responder=bad)
            self.assertEqual(code, 2)
            self.assertIn("request_failed", report["issues"])
            self.assertEqual(report["summary"]["probes_verified"], 0)

    def test_incomplete_replies_are_not_valid_probes(self):
        for level, changes in (
                ("root", {"status": "failed"}), ("root", {"object": "chat.completion.chunk"}),
                ("root", {"input_truncated": True}), ("choice", {"status": "incomplete"}),
                ("root", {"truncated": True}), ("choice", {"truncated": True}),
                ("message", {"truncated": True}), ("choice", {"text": self.secret}),
                ("root", {"timings": {"cache_n": P1 + C1 - 1, "prompt_n": P2}}),
                ("root", {"timings": {"cache_n": P1 + C1 - 1, "predicted_n": C1 + 1}}),
                ("message", {"incomplete_details": {"reason": self.secret}}),
                ("message", {"status": "failed"}), ("message", {"audio": {}}),
                ("usage", {"prompt_tokens_details": {"audio_tokens": 1, "cached_tokens": 99}}),
                ("usage", {"completion_tokens_details": {"reasoning_tokens": C1 + 1}}),
                ("usage", {"completion_tokens_details": {"audio_tokens": 1}}),
                ("usage", {"completion_tokens_details": {"accepted_prediction_tokens": False}})):
            def bad(*args):
                response = self.reply(*args)
                if self.calls == 2:
                    choice = response["choices"][0]
                    parts = dict(root=response, choice=choice, message=choice["message"],
                                 usage=response["usage"])
                    parts[level].update(changes)
                return response
            with self.subTest(level=level, changes=changes):
                self.calls = 0
                code, report = self.invoke("--out", "-", responder=bad)
                self.assertEqual(code, 2)
                self.assertIn("request_failed", report["issues"])
                self.assertEqual(report["summary"]["probes_verified"], 0)

    def test_optional_timings_do_not_imply_reuse_or_a_miss(self):
        item = {"usage": {"prompt_tokens": 10, "completion_tokens": 1},
                "timings": {"prompt_n": 10, "predicted_n": 1}}
        for omitted in ({}, {"cache_n": None}):
            item["timings"].update(omitted)
            self.assertIsNone(cachecheck.cached_tokens(item))
            self.assertTrue(cachecheck.consistent_timings(item))
        item["timings"] = {"cache_n": 9, "prompt_n": 1, "predicted_n": 1}
        self.assertTrue(cachecheck.consistent_timings(item))
        item["timings"]["prompt_n"] = True
        self.assertFalse(cachecheck.consistent_timings(item))

    def test_optional_metadata_and_reasoning_in_text_probes(self):
        def valid(*args):
            response = self.reply(*args)
            if "choices" in response:
                response.update(object="chat.completion", status="completed",
                                input_truncated=False, truncated=False, incomplete_details=None)
                response["choices"][0].update(text=None, truncated=False)
                response["usage"]["completion_tokens_details"] = {
                    "reasoning_tokens": 2, "audio_tokens": 0, "accepted_prediction_tokens": None}
            return response
        code, report = self.invoke("--out", "-", responder=valid)
        self.assertEqual(code, 0)
        self.assertEqual(report["summary"]["probes_verified"], 1)

    def test_same_text_across_paths_can_have_different_tokenizations(self):
        def different_lengths(*args):
            response = self.reply(*args)
            if self.calls in (2, 4):
                response["usage"]["completion_tokens"] += 1
            return response
        self.calls = 0
        code, report = self.invoke("--out", "-", responder=different_lengths)
        self.assertEqual(code, 0)
        self.assertEqual(report["summary"]["probes_verified"], 1)
        self.assertEqual(report["issues"], [])

    def test_ambiguous_http_json_is_rejected(self):
        for raw in (b'{"usage":{"prompt_tokens":1,"prompt_tokens":2}}', b'{"x":NaN}'):
            with patch("urllib.request.urlopen") as opened:
                opened.return_value.__enter__.return_value.read.return_value = raw
                with self.assertRaises(cachecheck.InvalidJSON):
                    cachecheck.http_json("http://example.invalid")

    def test_finish_reason_and_clipping_semantics(self):
        for divergent, changed_calls, reason, expected in (
                (True, (2, 4), "length", 1),       # different bounded answers
                (False, (2, 4, 5, 6), "length", 0),
                (False, (2, 4), "length", 2),      # same text, different stops
                (True, (2,), "length", 2),         # repeat did not match
                (False, (1, 3), "content_filter", 2),
                (False, (5, 6), None, 2)):
            def clipped(*args):
                response = self.reply(*args)
                if self.calls in changed_calls:
                    response["choices"][0]["finish_reason"] = reason
                return response
            self.calls = 0
            self.diverge = divergent
            code, report = self.invoke("--out", "-", responder=clipped)
            self.assertEqual(code, expected)
            self.assertEqual(report["summary"]["probes_truncated"], int(reason == "length"))
            self.assertEqual("inconsistent_comparison" in report["issues"], expected == 2)

    @unittest.skipUnless(hasattr(os, "fchmod"), "requires POSIX permissions")
    def test_ordered_vector_only_in_private_file(self):
        def mixed(*args):
            self.diverge = 6 <= self.calls < 12
            reply = self.reply(*args)
            if self.calls == 14:
                reply["usage"]["prompt_tokens_details"]["cached_tokens"] = P1
            if self.calls == 19:
                reply["choices"] *= 2  # Multiple completions are ambiguous.
            return reply
        code, report = self.invoke("--n", "4", "--out", "-", "--private-manifest", self.output,
                                   "--model-sha256", "3"*64, "--engine-build", "b12138",
                                   responder=mixed)
        self.assertEqual(code, 2)
        self.assertEqual(report["summary"]["probes_failed"], 1)
        self.assertNotIn("probe_results", json.dumps(report))
        with open(self.output) as fh:
            self.assertEqual(json.load(fh)["probe_results"],
                             ["same", "different", "invalid", "failed"])

    def test_malformed_props_are_different_from_an_unavailable_endpoint(self):
        def with_props(url, body, *args):
            if body is None:
                if isinstance(props, Exception):
                    raise props
                return props
            return self.reply(url, body, *args)
        for props in (self.secret, [], {"total_slots": True}, {"total_slots": 0},
                      {"total_slots": "1"}, {"model_path": [self.secret]},
                      cachecheck.InvalidJSON(self.secret)):
            code, report = self.invoke("--out", "-", responder=with_props)
            self.assertEqual(code, 2)
            self.assertEqual(report["issues"], ["invalid_server_properties"])
            self.assertIsNone(report["summary"]["multiple_slots"])
        props = cachecheck.RequestError("404 " + self.secret)
        code, report = self.invoke("--out", "-", responder=with_props)
        self.assertEqual(code, 0)
        self.assertIsNone(report["summary"]["multiple_slots"])

    def test_known_short_hit_at_coverage_boundary(self):
        def short_hit(*args):
            data = self.reply(*args)
            if self.calls == 2:
                data["usage"]["prompt_tokens_details"]["cached_tokens"] = P1
            return data
        for size, expected in ((5, 0), (4, 2)):
            self.calls = 0
            code, report = self.invoke("--n", str(size), "--out", "-", responder=short_hit)
            self.assertEqual(code, expected)
            self.assertEqual(report["summary"]["probes_verified"], size - 1)
            self.assertEqual(report["summary"]["probes_inconclusive"], 1)

    def test_errors_do_not_echo_paths_input_or_server_text(self):
        def broken(*args):
            raise ValueError(self.secret)
        self.assertEqual(self.invoke("--out", "-", responder=broken), (2, None))
        self.assertEqual(self.invoke("--probes", self.output), (2, None))
        self.assertEqual(self.invoke("--mode", self.secret), (2, None))
        self.assertEqual(self.invoke("--hit-tolerance", "-1"), (2, None))
        self.assertEqual(self.invoke("--out", self.folder), (2, None))

    def test_manifest_option_validation(self):
        flags = ["--private-manifest", self.output]
        for options in (flags, flags + ["--model-sha256", "0" * 63],
                        flags + ["--model-sha256", "g" * 64],
                        flags + ["--model-sha256", "a" * 64, "--engine-build", "https://x"],
                        ["--private-manifest", "-", "--model-sha256", "0" * 64],
                        ["--private-man", self.output, "--model-sha256", "a" * 64],
                        ["--engine-build", "b12138"], ["--environment-id", "x"],
                        ["--model-sha256", "a" * 64]):
            self.assertEqual(self.invoke("--out", "-", *options), (2, None))
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            cachecheck.main(["--base-url", "http://unused"] + flags)
        self.assertEqual(self.calls, 0)
        self.assertEqual(os.listdir(self.folder), [])

    @unittest.skipUnless(hasattr(os, "fchmod"), "requires POSIX permissions")
    def test_environment_label_is_private_and_run_ids_are_unique(self):
        opts = ["--out", "-", "--model-sha256", "d" * 64, "--engine-build", "b42"]
        for label in ("", "a" * 65, "x/y", "v\n2", "a b", "café", self.secret):
            self.assertEqual(self.invoke(*opts, "--private-manifest", self.output,
                                         "--environment-id", label), (2, None))
        self.assertEqual(self.calls, 0)
        run_ids = set()
        for i, label in enumerate((None, "a", "v1.GPU_0-bf16", "x" * 64)):
            path = self.output + str(i)
            extra = ["--environment-id", label] if label else []
            code, report = self.invoke(*opts, "--private-manifest", path, *extra)
            self.assertEqual(code, 0)
            with open(path) as fh:
                record = json.load(fh)
            self.assertEqual(record["environment_id_supplied"], label)
            self.assertRegex(record["run_id"], "^[a-f0-9]{32}$")
            self.assertNotIn(record["run_id"], json.dumps(report))
            self.assertNotIn("environment_id_supplied", json.dumps(report))
            run_ids.add(record["run_id"])
        self.assertEqual(len(run_ids), 4)

    @unittest.skipUnless(hasattr(os, "fchmod"), "requires POSIX permissions")
    def test_private_manifest_separate_and_bound(self):
        path = os.path.join(self.folder, "private.json")
        opts = ["--private-manifest", path, "--model-sha256", "A" * 64,
                "--engine-build", "vLLM-0.33.0"]
        prompts = os.path.join(self.folder, "custom.jsonl")
        with open(prompts, "w") as f:
            json.dump({"turn1": self.secret, "turn2": self.secret, "id": self.secret}, f)
        settings = ["--mode", "one-server", "--probes", prompts, "--seed", "179"]
        baseline = self.invoke("--out", "-", *settings)
        code, report = self.invoke("--out", self.output, *opts, *settings)
        self.assertEqual((code, report), baseline)
        self.assertEqual(code, 0)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        with open(self.output, "rb") as f:
            aggregate = f.read()
        with open(path) as f:
            raw = f.read()
        self.assertNotIn(self.secret, raw)
        self.assertNotIn("://", raw)
        self.assertNotIn(self.folder, raw)
        private = json.loads(raw)
        self.assertEqual(private["summary_sha256"], hashlib.sha256(aggregate).hexdigest())
        self.assertEqual(private["settings"]["seed"], 179)
        self.assertEqual(private["settings"]["hit_tolerance"], 64)
        self.assertEqual(private["engine_build_supplied"], "vLLM-0.33.0")
        self.assertIsNone(private["engine_build_reported"])
        self.assertEqual(private["model_sha256_supplied"], "a" * 64)
        for key in ("summary_sha256", "workload_sha256", "tool_source_sha256"):
            self.assertRegex(private[key], "^[a-f0-9]{64}$")
            self.assertNotIn(private[key].encode(), aggregate)
        self.assertNotIn(b"vLLM", aggregate)
        self.assertRegex(private["started_utc"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")

    @unittest.skipUnless(hasattr(os, "fchmod"), "requires POSIX permissions")
    def test_build_identity_and_selected_workload(self):
        def reported(url, body, *args):
            if body is None:
                return {"build_info": "b12138-f7b41cca4", "total_slots": 1}
            return self.reply(url, body, *args)
        opts = ["--out", "-", "--model-sha256", "3" * 64, "--private-manifest"]
        # A free-form server string requires an explicit safe build instead.
        self.assertEqual(self.invoke(*opts, self.output), (2, None))
        self.assertFalse(os.path.exists(self.output))
        self.assertEqual(self.calls, 0)
        hashes = []
        for size in (1, 2):
            path = self.output + str(size)
            code, report = self.invoke(*opts, path, "--n", str(size), responder=reported)
            self.assertEqual(code, 0)
            with open(path) as f:
                private = json.load(f)
            hashes.append(private["workload_sha256"])
            self.assertEqual(private["engine_build_reported"], "b12138-f7b41cca4")
            self.assertIsNone(private["engine_build_supplied"])
            self.assertNotIn("b12138", json.dumps(report))
        self.assertNotEqual(*hashes)

    @unittest.skipUnless(hasattr(os, "fchmod"), "requires POSIX permissions")
    def test_manifest_overwrite_and_collision_rejected_before_requests(self):
        opts = ["--model-sha256", "f" * 64, "--engine-build", "b12138",
                "--private-manifest", self.output]
        alias = os.path.join(self.folder, ".", os.path.basename(self.output))
        self.assertEqual(self.invoke(*opts, "--out", alias), (2, None))
        self.assertFalse(os.path.exists(self.output))
        with open(self.output, "w") as f:
            f.write("keep")
        self.assertEqual(self.invoke(*opts, "--out", "-"), (2, None))
        self.assertEqual(self.calls, 0)
        with open(self.output) as f:
            self.assertEqual(f.read(), "keep")


if __name__ == "__main__":
    unittest.main()
