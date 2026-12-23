"""Tests for the hosted command. Built from documentation, not from recorded real replies.

Every stand-in server here follows a provider's documentation as read on
2026-12-21. The pages are listed in reference/HOSTED.md. No provider is called.
Run this file directly to serve one stand-in: test_hosted.py PROVIDER PORT [KIND].
"""

import ast
import contextlib
import glob
import html
import io
import itertools
import json
import os
import re
import runpy
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import cachecheck
import hosted

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = "planted-key_Zq7/+Xw9\"L*m3|Rt5Vb8"      # with characters that each format escapes
ENV = "CACHECHECK_TEST_KEY"
FIREWORKS = "prompt_cache_isolation_key"
CLAUDE = "anthropic.claude-stand-in:0"
ACCOUNT = "123456789012"
SHAPES = ("anthropic", "openai-chat", "openai-responses", "azure", "bedrock", "deepseek",
          "gemini", "compatible")
VERDICTS = tuple(p for p in SHAPES if p != "gemini")
KINDS = ("same", "differs", "differs-once", "misses-vary", "hits-vary", "no-usage", "never-reads", "always-reads",
         "no-read-field", "cut-short")


def model_for(shape):
    """On Bedrock only a Claude model gets a verdict."""
    return CLAUDE if shape == "bedrock" else "stand-in:0"


def plain(value):
    """The text of a prompt in any of the shapes."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(plain(v) for v in value)
    if isinstance(value, dict):
        return " ".join(plain(value[k]) for k in ("role", "type", "content", "text") if k in value)
    return ""


class StandIn(ThreadingHTTPServer):
    """One provider shape with a prompt cache. The words of a prompt are its tokens."""

    daemon_threads = True

    def __init__(self, shape, kind="same", port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.shape, self.kind = shape, kind
        self.cache, self.lock = set(), threading.Lock()
        self.connections = 0
        self.requests = []       # (path, headers, body)
        self.scripted = {}       # request number: (status, headers, raw body)
        self.patch = {}          # fields to override in a normal reply
        self.answer = None
        self.answers = {}        # request number: text, for this request only
        self.hits = {}           # prompt: hits so far
        self.once = 2            # hits that differ with the kind differs-once
        self.stall = None        # event that a reply waits for
        self.url = "http://127.0.0.1:%d" % self.server_address[1]

    def get_request(self):
        self.connections += 1
        return super().get_request()

    def handle_error(self, request, client_address):
        # A client that leaves early shows up as a different error on each system.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)

    def __enter__(self):
        self.thread = threading.Thread(target=self.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.shutdown()
        self.server_close()

    def use_cache(self, body):
        """(space, on) for this request, by the rules on the provider's page."""
        if self.shape == "anthropic":
            return "", "cache_control" in body
        if self.shape == "bedrock":
            return "", "cachePoint" in json.dumps(body["messages"])
        if self.shape == "deepseek":
            return body.get("user_id"), True
        if self.shape == "compatible":
            return body.get(FIREWORKS), True
        mode = (body.get("prompt_cache_options") or {}).get("mode")
        return body.get("prompt_cache_key"), mode != "explicit"

    def reply(self, body, number):
        words = plain([body.get(k) for k in ("system", "system_instruction", "messages",
                                             "input")])
        size = len(words.split())
        space, on = self.use_cache(body)
        read = write = 0
        if on:
            if (space, words) in self.cache:
                read = size - 1
            else:
                write = size
                self.cache.add((space, words))
        if self.kind == "never-reads":
            read = 0
        if self.kind == "always-reads":
            read = size - 1
        text = self.answers.get(number) or self.answer or (
            "The total for this list is %d and the check is done." % size)
        if read:
            self.hits[words] = self.hits.get(words, 0) + 1
        if read and (self.kind == "differs" or (self.kind == "differs-once"
                                                and self.hits[words] <= self.once)):
            text = text.replace("and the check is done", "but one line needs a second look")
        if (self.kind == "misses-vary" and not read) or (self.kind == "hits-vary" and read):
            text += " Call %d." % number
        out = len(text.split())
        data = getattr(self, self.shape.replace("-", "_"))(body, text, size, read, write, out)
        if self.kind == "no-usage":
            data.pop("usage")
        if self.kind == "no-read-field":
            usage = data["usage"]
            for key in ("cache_read_input_tokens", "cacheReadInputTokens", "prompt_tokens_details",
                        "input_tokens_details", "prompt_cache_hit_tokens", "total_cached_tokens"):
                usage.pop(key, None)
        data.update(self.patch)
        return data

    def anthropic(self, body, text, size, read, write, out):
        return {"id": "msg_01%022d" % len(self.requests), "type": "message", "role": "assistant",
                "model": body["model"], "content": [{"type": "text", "text": text}],
                "stop_reason": "max_tokens" if self.kind == "cut-short" else "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": size - read - write, "output_tokens": out,
                          "cache_creation_input_tokens": write, "cache_read_input_tokens": read}}

    def openai_chat(self, body, text, size, read, write, out):
        return {"id": "chatcmpl-%020d" % len(self.requests), "object": "chat.completion",
                "created": 1, "model": body["model"], "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "length" if self.kind == "cut-short" else "stop"}],
                "usage": {"prompt_tokens": size, "completion_tokens": out,
                          "total_tokens": size + out,
                          "prompt_tokens_details": {"cached_tokens": read,
                                                    "cache_write_tokens": write}}}

    azure = openai_chat

    def compatible(self, *args):
        data = self.openai_chat(*args)
        del data["usage"]["prompt_tokens_details"]["cache_write_tokens"]
        return data

    def deepseek(self, body, text, size, read, write, out):
        data = self.openai_chat(body, text, size, read, write, out)
        data["system_fingerprint"] = "fp_stand_in"
        data["usage"].update(prompt_cache_hit_tokens=read, prompt_cache_miss_tokens=size - read,
                             prompt_tokens_details={"cached_tokens": read})
        return data

    def openai_responses(self, body, text, size, read, write, out):
        cut = self.kind == "cut-short"
        return {"id": "resp_%030d" % len(self.requests), "object": "response",
                "status": "incomplete" if cut else "completed", "error": None,
                "incomplete_details": {"reason": "max_output_tokens"} if cut else None,
                "model": body["model"], "output": [
                    {"type": "reasoning", "id": "rs_1", "summary": []},
                    {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                     "content": [{"type": "output_text", "text": text, "annotations": []}]}],
                "usage": {"input_tokens": size, "output_tokens": out, "total_tokens": size + out,
                          "input_tokens_details": {"cached_tokens": read,
                                                   "cache_write_tokens": write}}}

    def bedrock(self, body, text, size, read, write, out):
        return {"output": {"message": {"role": "assistant", "content": [{"text": text}]}},
                "stopReason": "max_tokens" if self.kind == "cut-short" else "end_turn",
                "metrics": {"latencyMs": 1},
                "usage": {"inputTokens": size - read - write, "outputTokens": out,
                          "totalTokens": size + out, "cacheReadInputTokens": read,
                          "cacheWriteInputTokens": write}}

    def gemini(self, body, text, size, read, write, out):
        return {"id": "v1_%030d" % len(self.requests), "model": body["model"],
                "status": "incomplete" if self.kind == "cut-short" else "completed",
                "steps": [{"type": "thought", "signature": "c2lnbmVk"},
                          {"type": "model_output", "content": [{"type": "text", "text": text}]}],
                "usage": {"total_input_tokens": size, "total_cached_tokens": read,
                          "total_output_tokens": out, "total_thought_tokens": 3,
                          "total_tokens": size + out + 3}}


class Handler(BaseHTTPRequestHandler):
    PATHS = {"anthropic": "/v1/messages", "openai-chat": "/chat/completions",
             "openai-responses": "/responses", "azure": "/chat/completions",
             "bedrock": "/model/stand-in/converse", "deepseek": "/chat/completions",
             "gemini": "/v1beta/interactions", "compatible": "/chat/completions"}
    KEYS = {"anthropic": "x-api-key", "azure": "api-key", "gemini": "x-goog-api-key"}

    def do_POST(self):
        server = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        with server.lock:
            server.requests.append((self.path, dict(self.headers.items()), body))
            number = len(server.requests)
            scripted = server.scripted.get(number, server.scripted.get("all"))
            if scripted:
                status, headers, raw = scripted
            else:
                status, headers, raw = self.normal(body, number)
        if server.stall:
            server.stall.wait(30)
        try:
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except ConnectionError:
            pass

    def normal(self, body, number):
        shape = self.server.shape
        name = self.KEYS.get(shape, "Authorization")
        given = self.headers.get(name, "")
        path = re.sub("^/model/[^/]+/", "/model/stand-in/", self.path)
        if path != self.PATHS[shape]:
            return 404, {}, b'{"error": {"message": "no such path"}}'
        if not given or (name == "Authorization" and not given.startswith("Bearer ")):
            return 401, {}, b'{"error": {"message": "no key"}}'
        if shape == "anthropic" and (self.headers.get("anthropic-version") != "2026-10-21"
                                     or "temperature" in body):
            return 400, {}, b'{"type": "error", "error": {"message": "bad version"}}'
        return (200, {"Content-Type": "application/json", "request-id": "req_stand_in"},
                json.dumps(self.server.reply(body, number)).encode("ascii"))

    def log_message(self, *args):
        pass


def error(shape, status, code, message, **more):
    """An error body in the documented shape."""
    if shape == "anthropic":
        body = {"type": "error", "error": dict({"type": code, "message": message}, **more),
                "request_id": "req_011CSHoEeqs5C35K2UUqR7Fy"}
    elif shape == "gemini":
        body = {"error": {"code": code, "message": message}}
    elif shape == "bedrock":
        # The pages that were read name the errors but do not show a JSON body.
        body = {"message": message}
    else:
        body = {"error": {"message": message, "type": more.get("type", code), "param": None,
                          "code": code}}
    return status, {}, json.dumps(body).encode("ascii")


def lose_folder(server, folder):
    """Put a file in place of the --save folder before the third reply, so that saving fails."""
    real = server.reply

    def reply(body, number):
        if number == 3:
            os.rename(folder, folder + "-moved")
            hosted.write_text(folder, "")
        return real(body, number)

    server.reply = reply


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name
        self.out = os.path.join(self.dir, "report.json")
        # No real key of the person who runs the tests is visible to them.
        env = {k: v for k, v in os.environ.items() if not re.search(r"API_KEY|TOKEN", k)}
        env[ENV] = KEY
        patch = mock.patch.dict(os.environ, env, clear=True)
        patch.start()
        self.addCleanup(patch.stop)

    def command(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = hosted.main([str(a) for a in argv])
            except SystemExit as exc:
                code = exc.code
        self.text = out.getvalue() + err.getvalue()
        return code

    def live(self, server, *argv, yes=True):
        args = ["--provider", server.shape, "--base-url", server.url, "--key-env", ENV,
                "--model", model_for(server.shape), "--n", 2, "--prompt-tokens", 60, "--pause", 0,
                "--max-tokens", 256, "--out", self.out]
        if server.shape == "compatible" and "--no-field" not in argv:
            args += ["--isolation-field", FIREWORKS]
        code = self.command(*(args + ["--yes"] * yes + [a for a in argv if a != "--no-field"]))
        self.report = None
        if os.path.exists(self.out):
            self.report = self.read(self.out)
        return code

    def offline(self, shape, folder, *argv):
        extra = ["--isolation-field", FIREWORKS] if shape == "compatible" else []
        code = self.command("--provider", shape, "--from-responses", folder, "--out", self.out,
                            *(extra + list(argv)))
        self.report = self.read(self.out) if os.path.exists(self.out) else None
        return code

    def forget_calls(self, folder):
        """As a folder of an earlier version, whose run file does not know each call."""
        path = os.path.join(folder, hosted.RUN_FILE)
        run = self.read(path)
        del run["calls_sha256"]
        hosted.write_text(path, json.dumps(run))

    @staticmethod
    def read(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def markdown(self):
        with open(os.path.join(self.dir, "report.md"), encoding="utf-8") as fh:
            return fh.read()

    def everything(self):
        """All text the command left behind: streams and files."""
        found = [self.text]
        for folder, _, names in os.walk(self.dir):
            for name in names:
                with open(os.path.join(folder, name), encoding="utf-8") as fh:
                    found.append(fh.read())
        return "\n".join(found)

    def assert_no_key(self):
        text = self.everything()
        text += html.unescape(text)
        for form in (KEY, json.dumps(KEY)[1:-1], json.dumps(json.dumps(KEY)[1:-1])[1:-1],
                     KEY[:12], KEY[-12:]):
            self.assertNotIn(form, text)


class VerdictTest(Case):
    def test_same_answer_on_proven_hits(self):
        for shape in VERDICTS:
            with self.subTest(shape), StandIn(shape) as server:
                self.assertEqual(self.live(server), 0, self.text)
                self.assertEqual(self.report["outcome"], "no_difference_detected")
                self.assertEqual(self.report["issues"], [])
                self.assertEqual(self.report["schema"], "llm-cachecheck-hosted-report")
                self.assertEqual(self.report["schema_version"], 1)
                for entry in self.report["probes"]:
                    self.assertTrue(entry["valid"])
                    for call in entry["calls"]:
                        if call["role"] == "miss":
                            self.assertEqual(call["cached_tokens"], 0)
                        if call["role"] == "hit":
                            self.assertGreater(call["cached_tokens"], 60)
                self.assertIn("probe  1/2: same (hits read", self.text)
                self.assertEqual(len(server.requests), self.report["plan"]["calls"])
                self.assert_no_key()

    def test_difference_on_a_hit(self):
        for shape in VERDICTS:
            with self.subTest(shape), StandIn(shape, "differs") as server:
                self.assertEqual(self.live(server), 1, self.text)
                self.assertEqual(self.report["outcome"], "divergence")
                entry = self.report["probes"][0]
                self.assertEqual(entry["result"], "different")
                self.assertLessEqual(len(entry["difference"]["hit"]), hosted.SPAN)
                self.assertIn("but one line", entry["difference"]["hit"])
                self.assertIn("and the check", entry["difference"]["miss"])
                self.assertIn("DIFFERENT (from character", self.text)

    def test_difference_inside_the_baseline_is_not_a_divergence(self):
        for kind, words in (("misses-vary", "recompute path did not repeat"),
                            ("hits-vary", "cache path did not repeat")):
            for shape in VERDICTS:
                with self.subTest((shape, kind)), StandIn(shape, kind) as server:
                    self.assertEqual(self.live(server), 2, self.text)
                    self.assertEqual(self.report["outcome"], "inconclusive")
                    self.assertEqual(self.report["summary"]["probes_diverged"], 0)
                    self.assertIn(words, self.report["probes"][0]["problems"])
                    self.assertIn("low_coverage", self.report["issues"])

    def test_no_verdict_without_usage_proof(self):
        for kind, words in (("no-usage", "missing or invalid token counts"),
                            ("no-read-field", "cache hit not confirmed: the usage block has no "
                                              "count of cached tokens"),
                            ("never-reads", "cache hit not confirmed: the provider reported 0 "
                                            "cached tokens")):
            for shape in VERDICTS:
                with self.subTest((shape, kind)), StandIn(shape, kind) as server:
                    self.assertEqual(self.live(server), 2, self.text)
                    self.assertFalse(self.report["probes"][0]["valid"])
                    self.assertIn(words, self.report["probes"][0]["problems"])
                    self.assertEqual("telemetry_unknown" in self.report["issues"],
                                     kind != "never-reads")

    def test_a_miss_that_read_the_cache_is_refused(self):
        for shape in ("openai-chat", "deepseek", "compatible"):
            with self.subTest(shape), StandIn(shape, "always-reads") as server:
                self.assertEqual(self.live(server), 2)
                self.assertIn("recompute_cache_reuse", self.report["issues"])
                self.assertIn("recompute path reused", self.text)

    def test_provider_without_a_miss_gives_observations(self):
        for shape in ("gemini", "compatible"):
            for kind in ("same", "differs"):
                with self.subTest((shape, kind)), StandIn(shape, kind) as server:
                    self.assertEqual(self.live(server, "--no-field"), 2, self.text)
                    self.assertEqual(self.report["outcome"], "inconclusive")
                    self.assertIn("no_miss_control", self.report["issues"])
                    self.assertIn("observations, not a pass", self.text)
                    seen = self.report["observations"]["answers_that_differ"]["miss_and_hit"]
                    self.assertEqual(seen["different"], 4 if kind == "differs" else 0)
                    self.assertEqual(seen["pairs"], 4)

    def test_answers_at_the_token_limit_can_be_compared(self):
        for shape in VERDICTS:
            with self.subTest(shape), StandIn(shape, "cut-short") as server:
                self.assertEqual(self.live(server), 0, self.text)
                self.assertEqual(self.report["probes"][0]["calls"][-1]["finish_reason"], "length")
                self.assertEqual(self.report["summary"]["probes_truncated"], 2)
                words = "2 of 2 probes had answers that were cut at the token limit"
                self.assertIn("Note: " + words, self.text)
                self.assertIn("Note: " + words, self.markdown())
        with StandIn("anthropic") as server:
            self.live(server)
            self.assertEqual(self.report["summary"]["probes_truncated"], 0)
            self.assertNotIn("cut at the token limit", self.everything())

    def test_bedrock_verdict_only_for_claude(self):
        """The page says that Nova reuses a cache and does not report it."""
        arn = "arn:aws:bedrock:us-east-1:"
        for model in ("anthropic.claude-haiku-5-5", "us.anthropic.claude-opus-4-5-20251101-v1:0",
                      "global.anthropic.claude-sonnet-5-5",
                      arn + ":foundation-model/anthropic.claude-haiku-5-5",
                      arn + ACCOUNT + ":inference-profile/us.anthropic.claude-haiku-5-5"):
            self.assertTrue(hosted.PROVIDERS["bedrock"].proves_miss(model), model)
        for model in ("amazon.nova-pro-v1:0", "us.amazon.nova-lite-v1:0", "amazon.ergo-1.0",
                      "global.openai.gpt-5.6-sol", "my-proxy-model", "not-anthropic.claude",
                      arn + ACCOUNT + ":application-inference-profile/abcdefghij12"):
            for kind in ("same", "differs"):
                with self.subTest((model, kind)), StandIn("bedrock", kind) as server:
                    folder = os.path.join(self.dir, re.sub(r"\W", "-", model + kind))
                    self.assertEqual(self.live(server, "--model", model, "--save", folder), 2)
                    marks = "cachePoint" in json.dumps(server.requests)
                    self.assertEqual(marks, "openai" not in model and "ergo" not in model)
                    for _ in range(2):
                        self.assertEqual(self.report["outcome"], "inconclusive")
                        self.assertIn("no_miss_control", self.report["issues"])
                        self.assertIn("Only for Anthropic Claude models", self.text)
                        self.assertIn("Only for Anthropic Claude models", self.markdown())
                        self.assertEqual(self.offline("bedrock", folder), 2)

    def test_the_limit_of_the_usage_numbers_is_shown(self):
        for shape, words in (("openai-chat", "does not prove that stored state was reused"),
                             ("openai-responses", "does not prove that stored state was reused"),
                             ("azure", "The Azure page does not say")):
            with self.subTest(shape), StandIn(shape) as server:
                self.live(server)
                self.assertIn(words, self.text)
                self.assertIn(words, self.markdown())

    def test_a_changed_model_gives_no_verdict(self):
        with StandIn("openai-chat", "differs") as server:
            changed = json.dumps(server.openai_chat({"model": "other"}, "x", 90, 0, 0, 1))
            server.scripted[7] = (200, {}, changed.encode("ascii"))
            self.assertEqual(self.live(server), 2)
            self.assertIn("serving_identity_changed", self.report["issues"])

    def test_coverage_limit_and_order_of_outcomes(self):
        ok = {"valid": True, "result": "same", "paths_differ": False, "problems": []}
        bad = dict(ok, valid=False, result="inconclusive")
        differs = dict(ok, result="different", paths_differ=True)
        failed = dict(bad, result="failed")
        for results, planned, stopped, changed, expected in (
                ([ok] * 4 + [bad], 5, None, False, ("no_difference_detected", 0)),
                ([ok] * 3 + [bad] * 2, 5, None, False, ("inconclusive", 2)),
                ([ok] * 9 + [failed], 10, None, False, ("inconclusive", 2)),
                ([differs, bad, bad], 3, None, False, ("inconclusive", 2)),
                ([differs, failed], 5, "stopped", False, ("inconclusive", 2)),
                ([differs, ok, ok, bad, bad], 5, None, False, ("inconclusive", 2)),
                ([differs, ok, ok, ok, bad], 5, None, False, ("divergence", 1)),
                ([differs, ok, ok, ok, failed], 5, None, False, ("divergence", 1)),
                ([differs] * 4, 5, "stopped", False, ("divergence", 1)),
                ([ok] * 4, 5, "stopped", False, ("inconclusive", 2)),
                ([differs], 1, None, True, ("inconclusive", 2))):
            with self.subTest(expected=expected, planned=planned):
                self.assertEqual(hosted.judge(planned, results, True, stopped, changed)[:2],
                                 expected)
        self.assertEqual(hosted.judge(1, [differs], False, None, False)[:2], ("inconclusive", 2))

    def test_the_short_name_openai(self):
        for name in ("openai", "openai-chat"):
            self.assertEqual(self.command("--provider", name, "--model", "m", "--dry-run"), 0)
            self.assertIn("Plan for OpenAI Chat Completions", self.text)

    def test_empty_answer_stops_the_probe(self):
        with StandIn("openai-chat") as server:
            server.answer = " "
            self.assertEqual(self.live(server), 2)
            self.assertEqual(len(server.requests), 2)
            self.assertIn("the first answer is empty", self.text)

    def test_thinking_is_kept_apart_from_the_answer(self):
        with StandIn("anthropic") as server:
            server.patch["content"] = [{"type": "thinking", "thinking": "", "signature": "x"},
                                       {"type": "text", "text": "Fine."}]
            self.assertEqual(self.live(server), 0, self.text)

    def test_tool_calls_and_refusals_are_not_compared(self):
        for shape, patch in (
                ("anthropic", {"content": [{"type": "tool_use", "id": "t", "input": {}}]}),
                ("openai-responses", {"output": [{"type": "function_call"}]}),
                ("bedrock", {"output": {"message": {"role": "assistant",
                                                    "content": [{"toolUse": {}}]}}}),
                ("openai-responses", {"status": "failed"}),
                ("gemini", {"steps": [{"type": "function_call"}]})):
            with self.subTest(shape), StandIn(shape) as server:
                server.patch.update(patch)
                self.assertEqual(self.live(server), 2)
                self.assertEqual(self.report["summary"]["probes_failed"], 2)
        with StandIn("anthropic") as server:
            server.patch["stop_reason"] = "refusal"
            self.assertEqual(self.live(server), 2)
            self.assertIn("missing or unsupported finish reason", self.text)


class RequestTest(Case):
    """What goes over the wire."""

    def target(self, shape, *argv):
        with StandIn(shape) as server:
            self.live(server, "--n", 1, *argv)
            return server.requests

    def test_only_the_cache_control_changes(self):
        for shape in VERDICTS:
            with self.subTest(shape):
                calls = [body for _, _, body in self.target(shape)][1:]
                field = FIREWORKS if shape == "compatible" else hosted.PROVIDERS[shape].isolation
                self.assertEqual(len({hosted.same_request(b, field) for b in calls}), 1)
                self.assertGreater(len({json.dumps(b) for b in calls}), 1)

    def test_cache_controls_as_documented(self):
        marks = [b.get("cache_control") for _, _, b in self.target("anthropic")]
        on = {"type": "ephemeral"}
        self.assertEqual(marks, [None, None, on, on, None, on])
        for shape in ("openai-chat", "openai-responses", "azure"):
            modes = [b["prompt_cache_options"]["mode"] for _, _, b in self.target(shape)]
            self.assertEqual(modes, ["explicit", "explicit", "implicit", "implicit", "explicit",
                                     "implicit"])
        points = ["cachePoint" in json.dumps(b) for _, _, b in self.target("bedrock")]
        self.assertEqual(points, [False, False, True, True, False, True])
        self.assertEqual(self.target("bedrock")[0][0],
                         "/model/anthropic.claude-stand-in%3A0/converse")
        users = [b["user_id"] for _, _, b in self.target("deepseek")]
        self.assertEqual(len(set(users)), 3)
        self.assertEqual((users[1], users[3]), (users[2], users[4]))
        self.assertTrue(all(re.fullmatch(r"[A-Za-z0-9_-]{1,512}", u) for u in users))

    def test_miss_by_key_for_older_models(self):
        for shape in ("openai-chat", "openai-responses", "azure"):
            with self.subTest(shape), StandIn(shape) as server:
                self.assertEqual(self.live(server, "--miss-by", "key"), 0, self.text)
                self.assertEqual(len(server.requests), 10)
                self.assertNotIn("prompt_cache_options", json.dumps(server.requests))
                self.assertEqual(len({b["prompt_cache_key"] for _, _, b in server.requests}), 6)

    def test_stored_answers_are_off_and_limits_are_sent(self):
        for shape, field in (("openai-chat", "max_completion_tokens"), ("azure",
                             "max_completion_tokens"), ("deepseek", "max_tokens"),
                             ("openai-responses", "max_output_tokens"),
                             ("anthropic", "max_tokens"), ("compatible", "max_tokens")):
            for _, _, body in self.target(shape, "--max-tokens", 77):
                self.assertEqual(body[field], 77)
                if shape.startswith("openai"):
                    self.assertIs(body["store"], False)
        self.assertEqual(self.target("bedrock", "--max-tokens", 77)[0][2]["inferenceConfig"],
                         {"maxTokens": 77})
        body = self.target("gemini", "--max-tokens", 77)[0][2]
        self.assertEqual(body["generation_config"]["max_output_tokens"], 77)
        self.assertIs(body["store"], False)

    def test_gemini_gets_its_own_steps_back(self):
        body = self.target("gemini")[1][2]
        self.assertEqual([s["type"] for s in body["input"]],
                         ["user_input", "thought", "model_output", "user_input"])

    def test_temperature_and_extra_fields(self):
        self.assertEqual(self.target("deepseek")[0][2]["temperature"], 0)
        self.assertNotIn("temperature", self.target("openai-chat")[0][2])
        self.assertEqual(self.target("openai-chat", "--temperature", "0.5")[0][2]["temperature"],
                         0.5)
        self.assertNotIn("temperature", self.target("compatible", "--temperature", "none")[0][2])
        body = self.target("openai-chat", "--extra-body", '{"reasoning_effort": "low"}')[0][2]
        self.assertEqual(body["reasoning_effort"], "low")

    def test_own_probes_with_a_system_message(self):
        path = os.path.join(self.dir, "probes.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"id": "case-1", "followup": "And then?", "messages": [
                {"role": "system", "content": "Be brief. Caf\u00e9."},
                {"role": "user", "content": "Hello there."}]}) + "\n")
        for shape in SHAPES:
            with self.subTest(shape), StandIn(shape) as server:
                args = ["--provider", shape, "--base-url", server.url, "--key-env", ENV, "--model",
                        model_for(shape), "--probes", path, "--pause", 0, "--out", self.out,
                        "--yes"]
                if shape == "compatible":
                    args += ["--isolation-field", FIREWORKS]
                self.assertEqual(self.command(*args), 2 if shape == "gemini" else 0, self.text)
                body = server.requests[-1][2]
                self.assertIn("Caf\u00e9", json.dumps(body, ensure_ascii=False))
                if shape in ("anthropic", "bedrock"):
                    self.assertEqual([m["role"] for m in body["messages"]],
                                     ["user", "assistant", "user"])
                self.assertEqual(self.read(self.out)["probes"][0]["probe_id"], "case-1")
                self.assertIn("look shorter than", self.text)

    def test_a_late_system_message_is_refused_where_it_has_no_place(self):
        path = os.path.join(self.dir, "probes.json")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump([{"followup": "b", "messages": [
                {"role": "user", "content": "a"}, {"role": "assistant", "content": "c"},
                {"role": "system", "content": "s"}, {"role": "user", "content": "d"}]}], fh)
        code = self.command("--provider", "anthropic", "--model", "m", "--probes", path,
                            "--dry-run")
        self.assertEqual(code, 2)
        self.assertIn("a system message after the first turn", self.text)

    def test_short_answers(self):
        usual, short = hosted.builtin_probes(1024), hosted.builtin_probes(1024, True)
        self.assertEqual([p["messages"] for p in usual], [p["messages"] for p in short])
        self.assertTrue(all("only" in p["followup"] for p in short))
        for shape in ("openai-chat", "anthropic"):
            with self.subTest(shape), StandIn(shape) as server:
                self.assertEqual(self.live(server, "--short-answers"), 0)
                self.assertIn("built-in made-up text, short answers", self.text)
                self.assertTrue(self.report["settings"]["short_answers"])
                server.answers = {i: "Answer %d." % i for i in range(1, 60)}
                self.assertEqual(self.live(server), 2)
                self.assertIn("Add --short-answers", self.report["next_step"])
                self.assertEqual(self.live(server, "--short-answers"), 2)
                self.assertNotIn("Add --short-answers", self.report["next_step"])

    def test_builtin_probes_are_fixed_and_long_enough(self):
        self.assertEqual(hosted.builtin_probes(4096), hosted.builtin_probes(4096))
        for minimum in (1024, 4096):
            for probe in hosted.builtin_probes(minimum):
                self.assertGreater(len(probe["messages"][0]["content"].split()), minimum)
        with contextlib.redirect_stdout(io.StringIO()):
            for shape in SHAPES:
                self.assertGreaterEqual(hosted.PROVIDERS[shape].min_tokens, 1024)


class SpendTest(Case):
    def test_dry_run_and_missing_yes_open_no_connection(self):
        for shape in SHAPES:
            with self.subTest(shape), StandIn(shape) as server:
                self.assertEqual(self.live(server, "--dry-run"), 0)
                self.assertIn("Nothing was sent", self.text)
                self.assertEqual(self.live(server, yes=False), 2)
                self.assertIn("Add --yes", self.text)
                self.assertEqual(server.connections, 0)
                self.assertIsNone(self.report)

    def test_dry_run_needs_no_key_and_shows_the_plan(self):
        code = self.command("--provider", "openai-responses", "--model", "m", "--dry-run")
        self.assertEqual(code, 0)
        for words in ("OPENAI_API_KEY (NOT SET)", "calls: 30 (6 for each probe), at most 65 with "
                      "second tests and retries", "tested once more, with 5 calls. That is at most "
                      "25 calls, and none if no probe differs", "output tokens: at most 66560", "api.openai.com"):
            self.assertIn(words, self.text)

    def test_the_plan_is_an_upper_bound(self):
        for shape in SHAPES:
            with self.subTest(shape), StandIn(shape) as server:
                self.live(server)
                plan = self.report["plan"]
                self.assertEqual(len(server.requests), plan["calls"])
                sent = sum(len(json.dumps(b, ensure_ascii=False).encode("utf-8"))
                           for _, _, b in server.requests)
                self.assertLessEqual(sent, plan["input_tokens_upper_bound"])
                self.assertLessEqual(self.report["tokens_reported"]["output"],
                                     plan["output_tokens_upper_bound"])

    def test_a_plan_over_a_limit_sends_nothing(self):
        with StandIn("anthropic") as server:
            for option, value in (("--max-calls", 11), ("--max-output-tokens", 12 * 256 - 1)):
                self.assertEqual(self.live(server, option, value), 2)
                self.assertIn("does not fit the limits", self.text)
            self.assertEqual(server.connections, 0)
            self.assertEqual(self.live(server, "--max-calls", 12, "--max-output-tokens",
                                       12 * 256), 0)

    def test_retries_count_against_the_limits(self):
        for option, value, used, words in (
                ("--max-calls", 12, 1, "limit of 12 calls"),
                ("--max-output-tokens", 12 * 256, 256, "limit of 3072 output tokens")):
            with self.subTest(option), StandIn("anthropic") as server:
                server.patch["usage"] = {"input_tokens": 9, "output_tokens": used,
                                         "cache_read_input_tokens": 0,
                                         "cache_creation_input_tokens": 0}
                # A broken reply may have been generated in full, so it is counted.
                server.scripted[2] = (500, {"retry-after-ms": "1"}, b"{}")
                self.assertEqual(self.live(server, option, value), 2)
                self.assertIn("run_stopped", self.report["issues"])
                self.assertIn(words, self.report["stopped"])
                self.assertEqual(len(server.requests), 12)

    def test_calls_are_paced(self):
        with StandIn("deepseek") as server, mock.patch.object(hosted.time, "sleep") as sleep:
            self.live(server, "--pause", 7, "--n", 1)
        waits = [c[0][0] for c in sleep.call_args_list]
        self.assertEqual(len([w for w in waits if 1 < w <= 7]), 4)


class ErrorTest(Case):
    def test_refused_calls_stop_the_run_after_one_call(self):
        cases = [("anthropic", 401, "authentication_error"), ("anthropic", 402, "billing_error"),
                 ("anthropic", 403, "permission_error"), ("anthropic", 404, "not_found_error"),
                 ("anthropic", 413, "request_too_large"),
                 ("anthropic", 400, "invalid_request_error"),
                 ("openai-chat", 401, "invalid_api_key"), ("openai-chat", 404, "model_not_found"),
                 ("openai-responses", 401, "invalid_api_key"),
                 ("openai-responses", 404, "model_not_found"), ("azure", 401, "401"),
                 ("deepseek", 401, "authentication_error"), ("deepseek", 402, "x"),
                 ("deepseek", 422, "x"), ("gemini", 401, "authentication"),
                 ("gemini", 402, "payment_required"), ("gemini", 403, "permission_denied"),
                 ("gemini", 404, "model_not_found"), ("bedrock", 400, "ValidationException"),
                 ("bedrock", 403, "AccessDeniedException"),
                 ("bedrock", 404, "ResourceNotFoundException"), ("compatible", 401, "x")]
        for shape, status, code in cases:
            with self.subTest((shape, status)), StandIn(shape) as server:
                server.scripted["all"] = error(shape, status, code, "This is what is wrong")
                self.assertEqual(self.live(server), 2)
                self.assertEqual(len(server.requests), 1)
                self.assertIn("HTTP %d" % status, self.report["stopped"])
                self.assertIn("This is what is wrong", self.report["stopped"])
                if shape != "bedrock":
                    self.assertIn(code, self.report["stopped"])
                lines = [x for x in self.text.splitlines() if x.startswith("Stopped: ")]
                self.assertEqual(len(lines), 1)
                self.assertEqual(self.report["summary"]["probes_not_run"], 1)
                self.assertNotIn("req_011", self.everything())

    def test_rate_limits_and_overload_are_retried(self):
        cases = [("anthropic", 429, "rate_limit_error"), ("anthropic", 529, "overloaded_error"),
                 ("anthropic", 500, "api_error"), ("anthropic", 504, "timeout_error"),
                 ("openai-chat", 429, "rate_limit_exceeded"), ("openai-chat", 429, "slow_down"),
                 ("openai-responses", 503, "server_is_overloaded"), ("azure", 429, "429"),
                 ("deepseek", 429, "x"), ("deepseek", 503, "x"),
                 ("bedrock", 429, "ThrottlingException"),
                 ("bedrock", 503, "ServiceUnavailableException"), ("compatible", 429, "x")]
        for shape, status, code in cases:
            for hint in ({"retry-after-ms": "5"}, {"retry-after": "0"}):
                with self.subTest((shape, code, hint)), StandIn(shape) as server:
                    _, _, raw = error(shape, status, code, "Slow down")
                    server.scripted[2] = (status, hint, raw)
                    self.assertEqual(self.live(server), 0, self.text)
                    self.assertEqual(self.report["spend"]["retries"], 1)
                    self.assertIn("HTTP %d" % status, self.text)
        with StandIn("gemini") as server:
            server.scripted[1] = error("gemini", 429, "too_many_requests", "Slow down")
            with mock.patch.object(hosted.time, "sleep") as sleep:
                self.live(server)
            self.assertEqual(self.report["spend"]["retries"], 1)
            self.assertTrue(any(1 <= c[0][0] <= 1.25 for c in sleep.call_args_list))

    def test_bedrock_error_names_come_from_the_header(self):
        with StandIn("bedrock") as server:
            server.scripted[1] = (400, {"x-amzn-ErrorType": "ThrottlingException:http://x/",
                                        "retry-after": "0"}, b'{"message": "Too many"}')
            self.assertEqual(self.live(server), 0, self.text)
            self.assertIn("HTTP 400 (ThrottlingException): Too many", self.text)

    def test_retries_are_bounded(self):
        with StandIn("anthropic") as server:
            _, _, raw = error("anthropic", 529, "overloaded_error", "Overloaded")
            server.scripted["all"] = (529, {"retry-after-ms": "1"}, raw)
            self.assertEqual(self.live(server, "--retries", 2), 2)
            self.assertEqual(len(server.requests), 3)
            self.assertIn("Gave up after 3 tries", self.report["stopped"])

    def test_waiting_does_not_help(self):
        spend = error("anthropic", 429, "rate_limit_error", "Limit",
                      details={"error_code": "enforced_spend_limit_reached"})
        quota = error("openai-chat", 429, "credit_balance_exhausted", "Limit",
                      type="insufficient_quota")
        old_quota = error("openai-chat", 429, "insufficient_quota", "Limit")
        daily = error("gemini", 429, "quota_exceeded", "Limit")
        for shape, reply, words in (
                ("anthropic", spend, "spend or usage limit"),
                ("openai-chat", quota, "spend or usage limit"),
                ("openai-chat", old_quota, "spend or usage limit"),
                ("gemini", daily, "spend or usage limit"),
                ("openai-chat", (429, {"x-should-retry": "false"}, b"{}"), "asks not to retry"),
                ("anthropic", (429, {"retry-after": "4000"}, b"{}"), "asks to wait 4000 seconds")):
            with self.subTest(words), StandIn(shape) as server:
                server.scripted["all"] = reply
                self.assertEqual(self.live(server), 2)
                self.assertEqual(len(server.requests), 1)
                self.assertIn(words, self.report["stopped"])

    def test_retry_hints(self):
        self.assertEqual(hosted.retry_hint({"retry-after-ms": "250", "retry-after": "9"}), 0.25)
        self.assertEqual(hosted.retry_hint({"retry-after": "9"}), 9)
        self.assertEqual(hosted.retry_hint({"retry-after": "Mon, 01 Jan 2001 00:00:00 GMT"}), 0)
        for value in ("soon", "", "nan", "inf"):
            self.assertIsNone(hosted.retry_hint({"retry-after": value}))

    def test_older_openai_model_gets_a_hint(self):
        with StandIn("openai-chat") as server:
            server.scripted["all"] = error("openai-chat", 400, "unknown_parameter",
                                           "Unknown parameter: prompt_cache_options")
            self.live(server)
            self.assertIn("Try --miss-by key", self.report["stopped"])

    def test_broken_replies_fail_one_probe(self):
        for raw in (b"not json", b"[]", b"{}", b'{"a": NaN}', b"\xff"):
            with self.subTest(raw), StandIn("anthropic") as server:
                server.scripted[1] = (200, {}, raw)
                self.assertEqual(self.live(server), 2)
                self.assertEqual([p["result"] for p in self.report["probes"]], ["failed", "same"])
                self.assertIn("request_failed", self.report["issues"])

    def test_odd_replies_do_not_lose_the_report(self):
        for shape, patch in (("anthropic", {"stop_reason": ["x"]}), ("bedrock", {"stopReason": {}}),
                             ("anthropic", {"content": [1]}), ("openai-chat", {"choices": [None]}),
                             ("openai-responses", {"output": [{"type": "message",
                                                               "content": [None]}]}),
                             ("gemini", {"steps": [{"type": "model_output"}]}),
                             ("anthropic", {"model": "\ud800"})):
            with self.subTest(patch), StandIn(shape) as server:
                server.patch.update(patch)
                self.live(server, "--save", os.path.join(self.dir, shape + str(len(str(patch)))))
                self.assertIsNotNone(self.report, self.text)

    def test_console_without_the_characters_of_an_answer(self):
        with StandIn("anthropic", "differs") as server:
            server.answer = "\u00e9\u4e2d\u6587 and the check is done"
            raw = io.BytesIO()
            console = io.TextIOWrapper(raw, encoding="ascii")
            with mock.patch.object(sys, "stdout", console):
                code = hosted.main(["--provider", "anthropic", "--base-url", server.url,
                                    "--key-env", ENV, "--model", "m", "--n", "1", "--pause", "0",
                                    "--out", self.out, "--yes"])
                sys.stdout.flush()
            self.assertEqual(code, 1)
            self.assertIn(b"\\u4e2d", raw.getvalue())

    def test_a_full_disk_stops_the_run_with_a_report(self):
        with StandIn("anthropic") as server, \
                mock.patch.object(hosted, "save_call", side_effect=OSError("disk full")):
            self.assertEqual(self.live(server, "--save", os.path.join(self.dir, "calls")), 2)
            self.assertIn("cannot save a call", self.report["stopped"])
            self.assertEqual(len(server.requests), 1)

    def test_slow_reply_and_client_that_leaves(self):
        with StandIn("anthropic") as server:
            server.stall = threading.Event()
            self.addCleanup(server.stall.set)
            self.assertEqual(self.live(server, "--timeout", "0.5", "--retries", 0), 2)
            self.assertIn("no complete reply (timed out)", self.report["stopped"])
            server.stall.set()
            server.stall = None
            self.assertEqual(self.live(server), 0, self.text)

    def test_connection_refused(self):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        code = self.command("--provider", "anthropic", "--base-url", "http://127.0.0.1:%d" % port,
                            "--model", "m", "--key-env", ENV, "--retries", 0, "--yes", "--out",
                            self.out)
        self.assertEqual(code, 2)
        self.assertIn("no complete reply", self.text)

    def test_a_repeated_response_id_is_a_stored_answer(self):
        with StandIn("anthropic") as server:
            server.patch["id"] = "msg_same"
            self.assertEqual(self.live(server), 2)
            self.assertIn("repeated response ID", self.text)

    def test_an_error_of_the_command_exits_2(self):
        with mock.patch.object(hosted, "make_plan", side_effect=RuntimeError(KEY)):
            self.assertEqual(self.command("--provider", "deepseek", "--model", "m", "--dry-run"), 2)
        self.assertIn("NO VERDICT. The command failed: RuntimeError", self.text)
        self.assert_no_key()

    def test_unwritable_output_is_found_before_the_first_call(self):
        with StandIn("anthropic") as server:
            blocker = os.path.join(self.dir, "file")
            hosted.write_text(blocker, "x")
            self.assertEqual(self.live(server, "--out", os.path.join(blocker, "r.json")), 2)
            self.assertEqual(server.connections, 0)


class KeyTest(Case):
    def test_key_travels_only_in_its_header(self):
        for shape in SHAPES:
            with self.subTest(shape), StandIn(shape) as server:
                self.live(server)
                name = Handler.KEYS.get(shape, "Authorization")
                for path, headers, body in server.requests:
                    held = [k for k, v in headers.items() if KEY in v]
                    self.assertEqual([h.lower() for h in held], [name.lower()])
                    self.assertNotIn(KEY, path + str(body))

    def test_echoed_key_never_comes_out(self):
        for shape in SHAPES:
            for form in (KEY, KEY[:20] + "...", KEY.replace("/", "%2F").replace("+", "%2B")
                         .replace('"', "%22").replace("*", "%2A").replace("|", "%7C")):
                for status in (401, 429, 500, 200):
                    with self.subTest((shape, status)), StandIn(shape, "differs") as server:
                        if status == 200:
                            server.answer = "Your header was " + form + "and the check is done"
                        else:
                            _, _, raw = error(shape, status, "type-" + form, "Bad key " + form)
                            server.scripted["all"] = (status, {"retry-after": "0"}, raw)
                        self.live(server, "--retries", 1, "--n", 1, "--keep-ids")
                        if status != 200:
                            self.assertIn("[key removed]", self.everything())
                        elif shape != "gemini":
                            self.assertIn("emoved]", self.report["probes"][0]["difference"][
                                "miss"])
                        self.assertNotIn(KEY[-6:], self.everything())
                        self.assert_no_key()
                        self.assertNotIn("%2F%2BXw9%22", self.everything())

    def test_echoed_key_is_not_saved(self):
        with StandIn("anthropic") as server:
            server.answer = "I was called with " + KEY
            self.assertEqual(self.live(server, "--save", os.path.join(self.dir, "calls")), 0)
            self.assertIn("I was called with [key removed]", self.everything())
            self.assert_no_key()

    def test_masked_key_and_ids_are_removed_from_messages(self):
        with StandIn("openai-chat") as server:
            server.scripted["all"] = error(
                "openai-chat", 401, "invalid_api_key", "Incorrect API key provided: "
                "sk-ab***************wxyz in org-Ab12Cd34Ef56 (req_0123456789abcdef)")
            self.live(server)
            text = self.everything()
            for word in ("wxyz", "org-Ab12", "req_0123"):
                self.assertNotIn(word, text)
            self.live(server, "--keep-ids")
            self.assertIn("org-Ab12Cd34Ef56", self.report["stopped"])
            self.assertNotIn("wxyz", self.everything())

    def test_plain_http_is_only_for_this_computer(self):
        for url in ("http://example.com", "http://10.0.0.1", "http://127.0.0.1.example.com",
                    "http://localhost.example.com", "ftp://127.0.0.1", "https://", "example.com",
                    "https://user:pw@example.com", "https://example.com/?key=1"):
            with self.subTest(url):
                self.assertEqual(self.command("--provider", "anthropic", "--model", "m",
                                              "--base-url", url, "--dry-run"), 2)
        for url in ("http://localhost:1", "http://127.0.0.1:1", "http://[::1]:1",
                    "https://example.com/v1"):
            with self.subTest(url):
                self.assertEqual(self.command("--provider", "anthropic", "--model", "m",
                                              "--base-url", url, "--dry-run"), 0)

    def test_redirects_are_not_followed(self):
        with StandIn("anthropic") as other, StandIn("anthropic") as server:
            for status in (301, 302, 303, 307, 308):
                server.scripted["all"] = (status, {"Location": other.url + "/v1/messages"}, b"")
                self.assertEqual(self.live(server), 2)
                self.assertIn("HTTP %d" % status, self.report["stopped"])
            self.assertEqual(other.connections, 0)

    def test_a_key_typed_as_an_argument_is_not_repeated(self):
        os.environ["ANTHROPIC_API_KEY"] = KEY
        for argv in (["--key-env", KEY], ["--api-key", KEY], ["--n", KEY], [KEY],
                     ["--api-key=" + KEY]):
            with self.subTest(argv[0][:9]):
                self.assertEqual(self.command("--provider", "anthropic", "--model", "m",
                                              "--dry-run", *argv), 2)
                self.assert_no_key()

    def test_a_key_that_looks_like_a_variable_name_is_not_repeated(self):
        typed = "AIzaSyMadeUpMadeUpMadeUp"
        for more in (["--dry-run"], ["--yes"]):
            with self.subTest(more):
                self.command("--provider", "anthropic", "--model", "m", "--base-url",
                             "http://127.0.0.1:9", "--key-env", typed, *more)
                self.assertNotIn(typed, self.everything())
                self.assertIn("key: from the environment variable named in --key-env (NOT SET)",
                              self.text)
        self.assertIn("The environment variable named in --key-env is not set", self.text)
        os.environ[typed] = KEY         # the name of a variable that exists is no secret
        self.command("--provider", "anthropic", "--model", "m", "--key-env", typed, "--dry-run")
        self.assertIn("environment variable %s (set)" % typed, self.text)

    def test_missing_or_broken_key_sends_nothing(self):
        with StandIn("anthropic") as server:
            for value in (None, "", "short", KEY + "\n", "two words in a key"):
                with self.subTest(value):
                    os.environ.pop(ENV, None)
                    if value is not None:
                        os.environ[ENV] = value
                    self.assertEqual(self.live(server), 2)
                    self.assertIn("Nothing was sent", self.text)
            self.assertEqual(server.connections, 0)

    def test_key_as_a_model_name_stays_out_of_every_file(self):
        with StandIn("anthropic") as server:
            for patch, argv in (({"model": "m " + KEY}, []), ({}, ["--model", KEY])):
                server.patch = patch
                self.live(server, *argv)
                self.assertIn("&#91;key removed&#93;", self.markdown())
                self.assert_no_key()

    def test_account_ids_in_a_model_name(self):
        arn = "arn:aws:bedrock:us-east-1:%s:inference-profile/us.anthropic.claude-x" % ACCOUNT
        with StandIn("bedrock") as server:
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--model", arn, "--dry-run"), 0)
            self.assertNotIn(ACCOUNT, self.text)
            self.assertEqual(self.live(server, "--model", arn, "--save", folder), 0, self.text)
            self.assertIn(ACCOUNT, server.requests[0][0])
            self.assertEqual(self.offline("bedrock", folder), 0, self.text)
            self.assertEqual(self.offline("bedrock", folder, "--model", arn), 0, self.text)
            self.assertNotIn(ACCOUNT, self.everything())
            self.assertIn("inference-profile/us.anthropic.claude-x", self.everything())
        with StandIn("compatible") as server:
            server.patch["model"] = "arn:aws:x:%s:y" % ACCOUNT
            self.live(server, "--save", os.path.join(self.dir, "more"))
            self.assertEqual(self.report["models_reported"], ["arn:aws:x:[id removed]:y"])
            self.assertNotIn(ACCOUNT, self.everything())

    def test_own_address_of_every_provider_stays_out(self):
        for shape in SHAPES:
            with self.subTest(shape), StandIn(shape) as server:
                self.live(server)
                self.assertIn("address: your --base-url", self.text)
                self.assertEqual(self.report["settings"]["address"], "custom")
                self.assertNotIn(server.url, self.everything())

    def test_host_in_a_transport_error(self):
        reason = ssl.SSLCertVerificationError(
            1, "certificate is not valid for 'gateway.internal.example'")
        args = ("--provider", "anthropic", "--model", "m", "--key-env", ENV, "--retries", 0,
                "--base-url", "https://Gateway.internal.example/x", "--out", self.out, "--yes")
        with mock.patch.object(hosted.Client, "once", side_effect=urllib.error.URLError(reason)):
            self.assertEqual(self.command(*args), 2)
            self.assertIn("not valid for '[address removed]'", self.text)
            self.assertNotIn("gateway.internal", self.everything().lower())
            self.command(*(args + ("--keep-ids",)))
            self.assertIn("gateway.internal", self.everything())

    def test_item_ids_are_not_saved(self):
        with StandIn("openai-responses") as server:
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--save", folder), 0)
            for word in ("rs_1", "msg_1", "resp_"):
                self.assertNotIn(word, self.everything())
            self.assertEqual(self.offline("openai-responses", folder), 0, self.text)
            self.live(server, "--save", folder + "2", "--keep-ids")
            self.assertIn("rs_1", self.everything())

    def test_report_holds_no_ids_and_no_private_address(self):
        with StandIn("anthropic") as server:
            self.live(server)
            text = self.everything()
            self.assertNotIn("msg_01", text)
            self.assertNotIn(server.url, text)
            self.live(server, "--keep-ids")
            self.assertIn(server.url, self.everything())


class OfflineTest(Case):
    KEYS = ("confirm", "outcome", "exit_code", "issues", "stopped", "summary", "reason", "next_step",
            "repeats")

    def same_offline(self, shape, folder, *argv):
        before = self.report
        self.assertEqual(self.offline(shape, folder, *argv), before["exit_code"], self.text)
        for key in self.KEYS:
            self.assertEqual(self.report[key], before[key])

    def test_a_stopped_run_stays_stopped(self):
        for number in (1, 13, 15):
            with self.subTest(number), StandIn("anthropic") as server:
                folder = os.path.join(self.dir, "calls-%d" % number)
                server.scripted[number] = error("anthropic", 401, "authentication_error", "No")
                self.assertEqual(self.live(server, "--n", 5, "--save", folder), 2)
                self.same_offline("anthropic", folder)
                self.assertEqual(self.report["summary"]["probes_planned"], 5)
                self.assertIn("HTTP 401", self.report["stopped"])
                self.offline("anthropic", folder, "--no-text")
                self.assertEqual(self.report["stopped"], "the saved run did not finish")

    def test_a_failed_probe_stays_failed(self):
        repeated = {"id": "msg_same"}
        for name, reply, patch in (("no-json", b"not json", {}), ("empty", b"{}", {}),
                                   ("repeated", None, repeated)):
            with self.subTest(name), StandIn("anthropic") as server:
                folder = os.path.join(self.dir, name)
                server.patch = patch
                if reply is not None:
                    server.scripted[1] = (200, {}, reply)
                self.assertEqual(self.live(server, "--save", folder), 2)
                self.same_offline("anthropic", folder)
                self.assertIn("request_failed", self.report["issues"])

    def test_a_difference_before_the_stop_counts_with_enough_probes(self):
        for stop, code, low in ((8, 2, True), (20, 2, True), (26, 1, False)):
            with self.subTest(stop), StandIn("anthropic", "differs") as server:
                folder = os.path.join(self.dir, "calls-%d" % stop)
                server.scripted[stop] = error("anthropic", 401, "authentication_error", "No")
                self.assertEqual(self.live(server, "--n", 5, "--no-confirm", "--save", folder),
                                 code)
                if low:
                    self.assertIn("The run stopped early. Only ", self.report["reason"])
                    self.assertIn("this is not a finding", self.report["reason"])
                self.same_offline("anthropic", folder)

    def test_run_that_was_killed_or_lost_a_folder(self):
        with StandIn("anthropic") as server:
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--save", folder), 0)
            path = os.path.join(folder, hosted.RUN_FILE)
            run = self.read(path)
            hosted.write_text(path, json.dumps(dict(run, finished=False, probes=[])))
            self.assertEqual(self.offline("anthropic", folder), 2)
            self.assertIn("the saved run did not finish", self.report["stopped"])
            hosted.write_text(path, json.dumps(dict(run, probes_planned=3, probes=run["probes"] + [
                {"folder": "probe-003", "probe_id": None, "failure": None}])))
            self.assertEqual(self.offline("anthropic", folder), 2)
            self.assertIn("the folder of this probe is missing", self.text)
            for change in ({"probes_planned": 1}, {"schema": "x"}, {"probes": [1]},
                           {"probes": run["probes"][:1]}, {"provider": "deepseek"}):
                with self.subTest(change):
                    hosted.write_text(path, json.dumps(dict(run, **change)))
                    self.assertEqual(self.offline("anthropic", folder), 2)
                    self.assertIn("NO VERDICT. ", self.text)
                    self.assertIn(hosted.RUN_FILE, self.text)

    def test_the_run_file_is_there_during_the_run(self):
        with StandIn("anthropic") as server, \
                mock.patch.object(hosted, "run_live", side_effect=RuntimeError):
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--save", folder), 2)
            self.assertIs(self.read(os.path.join(folder, hosted.RUN_FILE))["finished"], False)
            self.assertEqual(self.offline("anthropic", folder), 2)

    def test_the_run_file_knows_the_isolation_field(self):
        with StandIn("compatible") as server:
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--save", folder), 0)
            code = self.command("--provider", "compatible", "--from-responses", folder, "--out",
                                self.out)
            self.assertEqual(code, 0, self.text)
            folder += "-without"
            self.assertEqual(self.live(server, "--no-field", "--save", folder), 2)
            code = self.command("--provider", "compatible", "--from-responses", folder, "--out",
                                self.out)
            self.assertEqual(code, 2)
            self.assertIn("no_miss_control", self.read(self.out)["issues"])

    def test_hand_made_folder_has_no_known_plan(self):
        with StandIn("anthropic") as server:
            folder = os.path.join(self.dir, "calls")
            self.live(server, "--save", folder)
            self.assertIs(self.report["summary"]["planned_number_known"], True)
            os.remove(os.path.join(folder, hosted.RUN_FILE))
            self.assertEqual(self.offline("anthropic", folder), 0)
            self.assertIs(self.report["summary"]["planned_number_known"], False)
            self.assertIn("the number of planned probes is unknown", self.text)

    def test_bedrock_calls_name_their_model(self):
        with StandIn("bedrock", "differs") as server:
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--save", folder), 1)
            os.remove(os.path.join(folder, hosted.RUN_FILE))
            self.assertEqual(self.offline("bedrock", folder), 1)
            self.assertEqual(self.report["model_requested"], CLAUDE)
            self.assertEqual(self.offline("bedrock", folder, "--model", "other"), 2)
            self.assertIn("not the model that the saved calls name", self.text)
            files = sorted(glob.glob(os.path.join(folder, "*", "*.request.json")))
            self.assertEqual({self.read(f)["modelId"] for f in files}, {CLAUDE})
            hosted.write_text(files[0], json.dumps(dict(self.read(files[0]),
                                                        modelId="anthropic.claude-other")))
            self.assertEqual(self.offline("bedrock", folder), 2)
            self.assertIn("do not all name the same model", self.text)
            for path in glob.glob(os.path.join(folder, "**", "*.request.json"), recursive=True):
                body = self.read(path)
                del body["modelId"]
                hosted.write_text(path, json.dumps(body))
            self.assertEqual(self.offline("bedrock", folder), 2)
            self.assertIn("The saved calls do not name the model", self.text)
            self.assertIn("The saved calls do not name the model", self.markdown())
            self.assertIn("not named", self.markdown())
            self.assertEqual(self.offline("bedrock", folder, "--model", CLAUDE), 1, self.text)

    def test_saved_calls_give_the_same_result(self):
        for shape in SHAPES:
            for kind in ("same", "differs", "misses-vary", "no-read-field"):
                with self.subTest((shape, kind)), StandIn(shape, kind) as server:
                    folder = os.path.join(self.dir, shape, kind)
                    code = self.live(server, "--save", folder)
                    before, sent = self.report, server.connections
                    self.assertNotIn("stand_in", self.text)
                    self.assertEqual(self.offline(shape, folder), code, self.text)
                    self.assertEqual(server.connections, sent)
                    for key in self.KEYS:
                        self.assertEqual(self.report[key], before[key])
                    self.assertEqual(self.report["model_requested"], before["model_requested"])
                    for new, old in zip(self.report["probes"], before["probes"]):
                        for key in ("result", "problems", "first_difference_char", "difference"):
                            self.assertEqual(new[key], old[key])
                        # The files say which call is which, not when it was sent.
                        old["calls"].sort(key=lambda c: hosted.ROLES.index(c["role"]))
                        for key in ("role", "cached_tokens", "answer_sha256", "request_sha256"):
                            self.assertEqual([c[key] for c in new["calls"]],
                                             [c[key] for c in old["calls"]])

    def test_saver_scripts(self):
        names = {"anthropic": "anthropic", "openai-chat": "openai_chat", "azure": "azure",
                 "openai-responses": "openai_responses", "bedrock": "bedrock",
                 "deepseek": "deepseek", "gemini": "gemini", "compatible": "fireworks"}
        prompt = os.path.join(self.dir, "first.txt")
        hosted.write_text(prompt, "A synthetic question. " * 30)
        env = {name: KEY for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY",
                                      "AZURE_OPENAI_API_KEY", "AWS_BEARER_TOKEN_BEDROCK",
                                      "DEEPSEEK_API_KEY", "FIREWORKS_API_KEY")}
        env.update(AZURE_OPENAI_ENDPOINT="https://stand-in.openai.azure.com",
                   AWS_REGION="us-east-1")
        real = hosted.urllib.request.Request
        for shape, kind in [(s, "same") for s in SHAPES] + [(s, "differs") for s in VERDICTS]:
            with self.subTest((shape, kind)), StandIn(shape, kind) as server:
                hosts, folder = [], os.path.join(self.dir, "saved-%s-%s" % (shape, kind))

                def request(url, *args, **kwargs):
                    hosts.append(url)
                    return real(server.url + Handler.PATHS[shape], *args, **kwargs)

                script = os.path.join(HERE, "examples", "hosted", "save_%s.py" % names[shape])

                def save(place):
                    with mock.patch.dict(os.environ, env), \
                            mock.patch.object(sys, "argv", [script, model_for(shape), prompt,
                                                            place]), \
                            mock.patch("urllib.request.Request", request), \
                            mock.patch("time.sleep"), contextlib.redirect_stdout(io.StringIO()):
                        runpy.run_path(script)

                save(folder)
                path = Handler.PATHS[shape].replace("stand-in", CLAUDE.replace(":", "%3A"))
                self.assertTrue(all(h.startswith("https://") and h.endswith(path)
                                    for h in hosts), hosts)
                if kind == "differs":       # the second test as the guide says how to make it
                    self.assertEqual(self.offline(shape, folder), 2)
                    self.assertIn("In the second test: 1 not run.", self.text)
                    save(folder + "-again")
                    os.rename(os.path.join(folder + "-again", "first"),
                              os.path.join(folder, "first", "confirm"))
                    self.assertEqual(self.offline(shape, folder), 1, self.text)
                    self.assertIn("second test: CONFIRMED", self.text)
                    continue
                self.assertEqual(self.offline(shape, folder), 2 if shape == "gemini" else 0,
                                 self.text)
                self.assertIn("probe  1/1 (first)", self.text)
                self.assert_no_key()

    def write(self, name, value, folder="calls/p1"):
        place = os.path.join(self.dir, *folder.split("/"))
        os.makedirs(place, exist_ok=True)
        hosted.write_text(os.path.join(place, name), value if isinstance(value, str)
                          else json.dumps(value))

    def test_older_gemini_replies(self):
        for name, read in (("miss-1", None), ("miss-2", 0), ("hit-1", 80), ("hit-2", 80)):
            usage = {"promptTokenCount": 90, "candidatesTokenCount": 2}
            if read is not None:
                usage["cachedContentTokenCount"] = read
            self.write(name + ".request.json", {"contents": [{"parts": [{"text": "x"}]}]})
            self.write(name + ".response.json", {
                "candidates": [{"content": {"role": "model", "parts": [{"text": "Yes."}]},
                                "finishReason": "STOP"}], "usageMetadata": usage})
        self.assertEqual(self.offline("gemini", os.path.join(self.dir, "calls")), 2)
        self.assertIn("recompute path not confirmed", self.text)

    def test_a_changed_request_is_found(self):
        with StandIn("anthropic") as server:
            folder = os.path.join(self.dir, "calls")
            self.live(server, "--n", 1, "--save", folder)
            self.forget_calls(folder)
            path = os.path.join(folder, "probe-001", "hit-2.request.json")
            body = self.read(path)
            body["max_tokens"] += 1
            hosted.write_text(path, json.dumps(body))
            self.assertEqual(self.offline("anthropic", folder), 2)
            self.assertIn("the request changed between the calls", self.text)

    def test_a_request_without_a_prompt_proves_nothing(self):
        for shape in VERDICTS:
            with self.subTest(shape), StandIn(shape, "differs") as server:
                folder = os.path.join(self.dir, shape)
                self.assertEqual(self.live(server, "--n", 1, "--save", folder), 1)
                self.forget_calls(folder)
                files = sorted(glob.glob(os.path.join(folder, "*", "*.request.json")))
                saved = {f: self.read(f) for f in files}
                field = "input" if shape == "openai-responses" else "messages"

                def check(change, code, chosen=files):
                    for f in files:
                        hosted.write_text(f, json.dumps(change(dict(saved[f])) if f in chosen
                                                        else saved[f]))
                    self.assertEqual(self.offline(shape, folder), code, self.text)
                    if code == 2:
                        self.assertIn("a saved request holds no prompt", self.text)
                        self.assertFalse(self.report["probes"][0]["valid"])

                keep = {"modelId": CLAUDE} if shape == "bedrock" else {}
                check(lambda body: dict(keep), 2)
                for empty in ([], "", [{}], None, [{"role": "user", "content": " "}]):
                    check(lambda body: dict(body, **{field: empty}), 2)
                check(lambda body: dict(keep), 2, [f for f in files if "hit-1" in f])
                # The opening call is not compared. Equal but for the cache fields is fine.
                check(lambda body: dict(keep), 1, [f for f in files if "opening" in f])
                check(lambda body: body, 1)

    def test_provider_rule_is_the_same_offline(self):
        """Two proven misses in a folder do not give a verdict that a live run cannot give."""
        for shape, model in (("gemini", None), ("compatible", None),
                             ("bedrock", "amazon.nova-pro-v1:0")):
            for kind in ("same", "differs"):
                with self.subTest((shape, kind)), StandIn(shape, kind) as server:
                    folder = os.path.join(self.dir, shape + kind)
                    self.assertEqual(self.live(server, "--no-field", "--save", folder, *(
                        ["--model", model] if model else [])), 2)
                for name in glob.glob(os.path.join(folder, "*", "miss-1.*")):
                    value = self.read(name)
                    hosted.write_text(name.replace("miss-1", "miss-2"), json.dumps(value))
                for run_file in (True, False):
                    if not run_file:
                        os.remove(os.path.join(folder, hosted.RUN_FILE))
                    code = self.command("--provider", shape, "--from-responses", folder, "--out",
                                        self.out)
                    self.report = self.read(self.out)
                    self.assertEqual(code, 2, self.text)
                    self.assertIn("no_miss_control", self.report["issues"])
                    self.assertEqual(self.report["summary"]["probes_valid"], 0)
                    self.assertIn("observations, not a pass", self.text)
                    self.assertRegex(self.text, r"Tokens read by misses: 0 and 0, by hits: \d+ and")
        # A field that the saved requests do not hold separates nothing.
        self.assertEqual(self.offline("compatible", os.path.join(self.dir, "compatiblediffers")), 2)
        self.assertIn("no value in the field that separates caches", self.text)

    def test_a_short_key_value_is_not_masked_offline(self):
        with StandIn("anthropic") as server:
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--save", folder), 0)
            names = set(self.report)
            for value in ("x", "e", "1", "probes"):
                with self.subTest(value):
                    os.environ[ENV] = value
                    self.assertEqual(self.offline("anthropic", folder, "--key-env", ENV), 0,
                                     self.text)
                    self.assertEqual(set(self.report), names)
                    self.assertNotIn("removed", self.everything())
            # A long value is masked in every text, but no field of the report loses its name.
            os.environ[ENV] = "probes_planned"
            self.assertEqual(self.offline("anthropic", folder, "--key-env", ENV), 0, self.text)
            self.assertEqual(self.report["summary"]["probes_planned"], 2)

    def test_broken_folders(self):
        folder = os.path.join(self.dir, "calls")
        for name, value, words in (("miss-1.request.json", {}, "needs a request file"),
                                   ("notes.json", {}, "unexpected file name"),
                                   ("miss-1.request.json", "{", "not valid JSON"),
                                   ("miss-1.request.json", "[]", "not a JSON object")):
            with self.subTest(words):
                self.write(name, value)
                self.assertEqual(self.offline("anthropic", folder), 2)
                self.assertIn(words, self.text)
                os.remove(os.path.join(folder, "p1", name))
        for place in (folder, os.path.join(self.dir, "absent")):
            self.assertEqual(self.offline("anthropic", place), 2)

    def test_saved_error_fails_the_probe(self):
        self.write("miss-1.request.json", {})
        self.write("miss-1.response.json", {"type": "error", "error": {"message": "Overloaded"}})
        self.assertEqual(self.offline("anthropic", os.path.join(self.dir, "calls")), 2)
        self.assertIn("miss-1: the saved response is an error: Overloaded", self.text)

    def test_block_marks_count_as_the_same_request(self):
        marked = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}]}]}
        unmarked = {"messages": [{"role": "user", "content": "x"}]}
        self.assertEqual(hosted.same_request(marked, None), hosted.same_request(unmarked, None))
        other = {"messages": [{"role": "user", "content": "y"}]}
        self.assertNotEqual(hosted.same_request(marked, None), hosted.same_request(other, None))


class SavedFolderTest(Case):
    """Two rules of the command line that also hold for a saved folder."""

    def test_the_isolation_field_of_a_run_file(self):
        for shape in ("compatible", "anthropic"):
            with StandIn(shape) as server:
                folder = os.path.join(self.dir, shape)
                self.assertEqual(self.live(server, "--n", 1, "--save", folder), 0)
            self.forget_calls(folder)
            path = os.path.join(folder, hosted.RUN_FILE)
            run = self.read(path)
            # The hits get another prompt. A field that hides this must not be taken.
            for name in glob.glob(os.path.join(folder, "*", "hit-*.request.json")):
                hosted.write_text(name, json.dumps(dict(self.read(name), messages=[
                    {"role": "user", "content": "another prompt"}])))
            for miss_by in ("key", "off"):
                for field in ("messages", "input", "model", "no such field"):
                    with self.subTest((shape, miss_by, field)):
                        hosted.write_text(path, json.dumps(dict(run, isolation_field=field,
                                                                miss_by=miss_by)))
                        code = self.command("--provider", shape, "--from-responses", folder,
                                            "--out", self.out)
                        self.assertEqual(code, 2, self.text)
                        self.assertIn("cannot be used" if miss_by == "key" else
                                      "the request changed between the calls" if
                                      shape == "anthropic" else "no way to get a second miss",
                                      self.text)
        hosted.write_text(path, json.dumps(dict(run, provider="compatible", miss_by="key",
                                                isolation_field=FIREWORKS)))
        self.assertEqual(self.command("--provider", "compatible", "--isolation-field", "other",
                                      "--from-responses", folder, "--out", self.out), 2)
        self.assertIn("not the one of --isolation-field", self.text)

    def test_more_than_five_misses_or_hits(self):
        with StandIn("anthropic", "differs") as server:
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--n", 1, "--repeats", 5, "--no-confirm", "--save",
                                       folder), 1)
        os.remove(os.path.join(folder, hosted.RUN_FILE))
        self.assertEqual(self.offline("anthropic", folder, "--no-confirm"), 1)
        for role in ("miss", "hit"):
            for number in (6, 12):
                for kind in ("request", "response"):
                    name = os.path.join(folder, "probe-001", "%s-%%d.%s.json" % (role, kind))
                    shutil.copy(name % 5, name % number)
                with self.subTest((role, number)):
                    self.assertEqual(self.offline("anthropic", folder, "--no-confirm"), 2)
                    self.assertIn("holds %s-%d. At most 5 misses and 5 hits" % (role, number),
                                  self.text)
                for kind in ("request", "response"):
                    os.remove(os.path.join(folder, "probe-001", "%s-%d.%s.json" % (
                        role, number, kind)))


class ChanceTest(Case):
    """A model that does not repeat itself must not look like a finding."""

    def answers(self, *probes):
        """Texts by request number, for Anthropic calls: opening, miss, write, hit, miss, hit."""
        return {6 * p + place: text for p, given in enumerate(probes)
                for place, text in zip((2, 4, 5, 6), given)}

    def test_low_coverage_comes_before_a_difference(self):
        with StandIn("anthropic") as server:
            # Misses and hits in the order miss, hit, miss, hit. One valid probe differs.
            server.answers = self.answers(["no", "yes"] * 2, ["no", "no", "yes", "yes"],
                                          ["no", "no", "yes", "no"], ["no", "yes", "no", "no"])
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--n", 5, "--save", folder), 2, self.text)
        for _ in range(2):
            self.assertEqual(self.report["outcome"], "inconclusive")
            seen = self.report["summary"]
            self.assertEqual([seen[k] for k in (
                "probes_valid", "probes_needed", "probes_differed_first", "misses_compared",
                "misses_agreed", "hits_compared", "hits_agreed")], [2, 4, 1, 5, 3, 5, 3])
            for words in ("The model did not repeat itself often enough on this run for a "
                          "difference to be told from chance. Only 2 of 5 probes were valid, and "
                          "at least 4 are needed. The misses agreed with each other in 3 of 5 "
                          "probes, and the hits in 3 of 5. In 1 valid probe the answer on a hit "
                          "differed. With so few valid probes this is not a finding.",
                          hosted.Anthropic.steadier, hosted.GUIDE):
                self.assertIn(words, self.text)
                self.assertIn(words, html.unescape(self.markdown()))
                self.assertIn(words, self.report["reason"] + self.report["next_step"])
            self.assertEqual(self.offline("anthropic", folder), 2)

    def test_low_coverage_for_another_reason_does_not_blame_the_model(self):
        with StandIn("anthropic", "never-reads") as server:
            self.assertEqual(self.live(server), 2)
            self.assertEqual(self.report["reason"],
                             "Only 0 of 2 probes were valid, and at least 2 are needed.")
            self.assertIsNone(self.report["next_step"])
            self.assertNotIn("What to do next", self.text)

    def test_variation_on_one_side_only_is_not_blamed_on_the_model(self):
        blame = "The model did not repeat itself often enough"
        for kind, one, other in (("hits-vary", "hits", "misses"),
                                 ("misses-vary", "misses", "hits")):
            with self.subTest(kind), StandIn("anthropic", kind) as server:
                self.assertEqual(self.live(server, "--repeats", 3), 2)
                words = ("Only the %s varied. The %s agreed with each other in every probe. This "
                         "may be linked to the cache, or it may be chance. This command gives no "
                         "verdict on it." % (one, other))
                for text in (self.text, self.markdown(), self.report["reason"]):
                    self.assertIn(words, text)
                    self.assertNotIn(blame, text)
                self.assertIn("If again only the %s vary" % one, self.report["next_step"])
                self.assertNotIn("thinking", self.report["next_step"])
        with StandIn("anthropic") as server:
            # Only hits vary in the first two probes, and one miss does in the third.
            server.answers = self.answers(["a", "b", "a", "c"], ["a", "b", "a", "c"],
                                          ["a", "b", "c", "b"], ["a"] * 4, ["a"] * 4)
            self.assertEqual(self.live(server, "--n", 5), 2)
            self.assertIn(blame, self.report["reason"])

    def test_the_next_step_fits_the_provider(self):
        for shape in VERDICTS:
            with self.subTest(shape), StandIn(shape) as server:
                server.answers = {i: "Answer %d." % i for i in range(1, 30)}
                self.assertEqual(self.live(server), 2)
                step = self.report["next_step"]
                self.assertIn(step, self.text)
                self.assertIn(step, html.unescape(self.markdown()))
                self.assertIn(hosted.PROVIDERS[shape].steadier, step)
                self.assertTrue(step.endswith(hosted.GUIDE))
                # The default version of the Anthropic API takes no temperature.
                self.assertEqual("--anthropic-version 2023-06-01 --temperature 0" in step,
                                 shape == "anthropic")
                extra = re.search(r"--extra-body '(.*?)'", step)
                self.assertEqual(extra is None, shape in ("deepseek", "compatible"))
                if extra:
                    self.assertEqual(self.command(
                        "--provider", shape, "--model", "m", "--base-url", "https://example.com",
                        "--dry-run", "--extra-body", extra.group(1)), 0, self.text)

    def test_every_report_has_the_three_counts(self):
        for kind, code, misses, hits, differ in (
                ("same", 0, 2, 2, 0), ("differs", 1, 2, 2, 2), ("misses-vary", 2, 0, 2, 0),
                ("hits-vary", 2, 2, 0, 0)):
            with self.subTest(kind), StandIn("deepseek", kind) as server:
                self.assertEqual(self.live(server), code)
                line = "Misses agreed with each other in %d of 2 probes, hits in %d of 2" % (
                    misses, hits)
                self.assertIn(line, self.text)
                self.assertIn(line, self.markdown())
                self.assertIn("%d of %d valid probes gave a different answer"
                              % (differ, 2 if code < 2 else 0), self.text)
                self.assertEqual(self.report["summary"]["misses_agreed"], misses)
                self.assertEqual(self.report["summary"]["hits_agreed"], hits)

    def test_every_divergence_says_that_it_can_be_chance(self):
        for k, again in ((2, "Run it again with --repeats 5"), (5, "Run it several times")):
            words = ("Note: 2 of 2 valid probes differed. Even %d misses that agree and %d hits "
                     "that agree can be chance. %s" % (k, k, again))
            folder = os.path.join(self.dir, str(k))
            with self.subTest(k), StandIn("openai-chat", "differs") as server:
                self.assertEqual(self.live(server, "--repeats", k, "--no-confirm", "--save",
                                           folder), 1)
                for _ in range(2):
                    self.assertIn(words, self.text)
                    self.assertIn(words, self.markdown())
                    self.assertIn(words[6:], self.report["notes"][0])
                    self.assertEqual(self.offline("openai-chat", folder), 1)
        with StandIn("openai-chat") as server:
            self.assertEqual(self.live(server), 0)
            self.assertNotIn("can be chance", self.text)

    def test_what_counts_here_and_not_with_share_only(self):
        """The guide names these. A probe without proof is not valid, and the others decide."""
        def probe(problem=None, differ=False):
            return {"valid": not problem, "result": "same", "paths_differ": differ,
                    "problems": [problem] if problem else []}
        for problem, issue in (("recompute path reused 7 cached tokens", "recompute_cache_reuse"),
                               ("the usage block has no count of cached tokens",
                                "telemetry_unknown")):
            for differ, outcome in ((True, "divergence"), (False, "no_difference_detected")):
                probes = [probe(problem), probe(differ=differ)] + [probe()] * 3
                self.assertEqual(hosted.judge(5, probes, True, None, False),
                                 (outcome, int(differ), [issue]))

    def test_the_note_on_varying_answers_appears_only_when_it_should(self):
        words = "Note: The model did not always repeat itself on this run"
        differ, vary, same = ["no", "yes"] * 2, ["no", "no", "yes", "no"], ["no"] * 4
        hits_vary = ["no", "yes", "no", "no"]
        for probes, code, there in (([differ, vary, same, same, same], 1, True),
                                    ([differ, hits_vary, same, same, same], 1, True),
                                    ([differ, same, same, same, same], 1, False),
                                    ([same, vary, same, same, same], 0, False),
                                    ([differ, vary, vary, same, same], 2, False)):
            with self.subTest((code, there)), StandIn("anthropic") as server:
                server.answers = self.answers(*probes)
                self.assertEqual(self.live(server, "--n", 5, "--no-confirm"), code)
                self.assertEqual(words in self.text, there)
                self.assertEqual(words in self.markdown(), there)
                if there:
                    self.assertIn("higher --repeats", self.markdown())
                    self.assertIn("higher --n", self.markdown())

    def script(self):
        return runpy.run_path(os.path.join(HERE, "examples", "hosted", "chance.py"))

    def test_seeded_chance_and_a_true_difference(self):
        """A small version of the tables in reference/HOSTED.md."""
        shares = self.script()["shares"]
        for rate, n, repeats, single, twice in ((0.5, 5, 2, 0.02, 0.0), (0.1, 5, 2, 0.03, 0.0),
                                                (0.5, 5, 3, 0.0, 0.0), (0.1, 10, 3, 0.0, 0.0)):
            with self.subTest((rate, n, repeats)):
                two, one = shares("2026", 100, rate, 0.0, n, repeats)
                self.assertEqual((one[1], two[1]), (single, twice))
                self.assertAlmostEqual(sum(two), 1)
                self.assertAlmostEqual(sum(one), 1)
        for share, found in ((1.0, 1.0), (0.5, 1.0), (0.1, 0.67)):
            with self.subTest(share):
                two, one = shares("2026", 100, 0.0, share, 10, 3)
                self.assertEqual((two[1], one[1]), (found, found))

    def test_steady_prompts_do_not_hide_a_few_that_vary(self):
        """The worst case: enough probes stay valid, so the coverage rule does not help."""
        script = self.script()
        for repeats, found in ((2, 0.25), (3, 0.08), (5, 0.0)):
            with self.subTest(repeats):
                two, one = script["shares"]("2026", 100, 0.5, 0.0, 10, repeats, 2)
                self.assertEqual((one[1], one[2]), (found, 0))
                self.assertLessEqual(two[1], 0.02)
                self.assertAlmostEqual(two[1] + two[2], one[1])
                for confirm, power in ((False, repeats), (True, 2 * repeats)):
                    self.assertAlmostEqual(
                        script["exact_false_alarm"]([0.5] * 2 + [0] * 8, repeats, confirm),
                        1 - (1 - 2 * 0.25 ** power) ** 2)

    def test_the_formula_for_a_second_test_against_every_outcome(self):
        """All answers of a small run, counted one by one."""
        exact, rates, k = self.script()["exact_false_alarm"], (0.5, 0.2), 2
        kinds = []
        for rate in rates:
            shares = {"same": 0.0, "bad": 0.0, "found": 0.0, "lost": 0.0}
            for bits in itertools.product((0, 1), repeat=4 * k):
                chance = 1.0
                for bit in bits:
                    chance *= rate if bit else 1 - rate
                a, b, c, d = (set(bits[i * k:i * k + k]) for i in range(4))
                shares["bad" if len(a) > 1 or len(b) > 1 else "same" if a == b else
                       "found" if (a, b) == (c, d) else "lost"] += chance
            kinds.append(shares)
        # Two probes need two valid ones. At least one difference has to come back.
        valid = [sum(v for key, v in s.items() if key != "bad") for s in kinds]
        none = [s["same"] + s["lost"] for s in kinds]
        self.assertAlmostEqual(exact(rates, k, True), valid[0] * valid[1] - none[0] * none[1])

    def test_a_chance_run_with_low_coverage_never_exits_1(self):
        one_run, low = self.script()["one_run"], 0
        for i in range(60):
            code, single = one_run(self.dir, "low/%d" % i, 0.3, 0.0, 5, 2)
            report = self.read(self.out)
            if "low_coverage" in report["issues"]:
                self.assertEqual((code, single), (2, 2))
                low += report["summary"]["probes_differed_first"] > 0
        self.assertGreater(low, 5)      # a rule without coverage would give exit 1 here

    def test_exact_formula_and_the_script_as_a_command(self):
        script = self.script()
        self.assertAlmostEqual(script["exact_false_alarm"]([0.5], 2), 0.125)
        self.assertAlmostEqual(script["exact_false_alarm"]([0.5], 3), 0.03125)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), \
                mock.patch.object(socket.socket, "connect", side_effect=AssertionError):
            script["main"](["--runs", "2", "--n", "1", "--repeats", "2", "--rates", "0.5"])
        self.assertIn("| 0.5 | 1 | 2 |", out.getvalue())
        self.assertIn("12.50%", out.getvalue())
        self.assertIn("0.781%", out.getvalue())

    def test_the_guide_holds_the_output_of_the_script(self):
        """Exact numbers are computed again. The measured ones need the full run."""
        with open(os.path.join(HERE, "reference", "HOSTED.md"), encoding="utf-8") as fh:
            guide = fh.read()
        script = self.script()
        exact = script["exact_false_alarm"]

        def shown(rates, repeats):
            return ("%.2f" % (100 * exact(rates, repeats)),
                    "%.3f" % (100 * exact(rates, repeats, True)))

        cells = r".* (\d+\.\d\d)% \| \d+\.\d% \| \d+\.\d% \| (\d+\.\d{3})% \|$"
        rows = re.findall(r"^\| (0\.\d+) \| (\d+) \| (\d) \|" + cells, guide, re.M)
        self.assertEqual(len(rows), 24)
        for rate, n, repeats, one, two in rows:
            self.assertEqual(shown([float(rate)] * int(n), int(repeats)), (one, two))
        rows = re.findall(r"^\| (\d) of (\d+) \| (0\.\d) \| \d+ \| (\d) \|" + cells, guide, re.M)
        self.assertEqual(len(rows), 36)
        for varying, n, rate, repeats, one, two in rows:
            rates = [float(rate)] * int(varying) + [0] * (int(n) - int(varying))
            self.assertEqual(shown(rates, int(repeats)), (one, two))
        half = r" (\d+\.\d{3})% \| (\d) \| (0\.\d) \| (\d+\.\d{3})% \|"
        rows = re.findall(r"^\| (\d+) \| (\d) \|" + half + half + "$", guide, re.M)
        self.assertEqual(len(rows), 8)
        for row in rows:
            for confirm, part in ((False, row[2:6]), (True, row[6:])):
                top = script["largest_false_alarm"](int(row[0]), int(row[1]), confirm)
                self.assertEqual(("%.3f" % (100 * top[0]), str(top[1]), str(top[2])), part[:3])
                self.assertEqual(part[3], part[0])      # own rates gave no larger share
        self.assertEqual("%.3f" % (100 * script["search_own_rates"]("2026", 5, 2, True, 2)),
                         "1.556")
        rows = re.findall(r"^\| (\d+) \| ([\d.]+)% \| ([\d.]+)% \| ([\d.]+)% \| ([\d.]+)% \|$",
                          guide, re.M)
        self.assertEqual([int(row[0]) for row in rows], list(script["OWN"]))
        for n, *shares in rows:
            for repeats, share in enumerate(shares, 2):
                top = script["largest_for_many"](int(n), repeats)
                self.assertEqual("%.3f" % (100 * top), share)
                if int(n) <= 10:        # the same as the other formula
                    other = script["largest_false_alarm"](int(n), repeats, True)
                    self.assertAlmostEqual(top, other[0])
                # The bound of the last line of the table.
                self.assertLess(float(share), 100 * int(n) * 2 * 0.25 ** (2 * repeats) + 0.001)

    def test_the_gate_in_the_guide_is_the_cheapest_that_the_rule_allows(self):
        with open(os.path.join(HERE, "reference", "HOSTED.md"), encoding="utf-8") as fh:
            guide = fh.read()
        script = self.script()
        table = script["gate_table"]((5, 10), (2, 3, 5))
        for n, repeats, confirm, calls, most, tokens, top in table:
            self.assertIn("| %d | %d | %s | %d | %d | %d | %.3f%% | %s |" % (
                n, repeats, "yes" if confirm else "no", calls, most, tokens, 100 * top,
                "yes" if top <= 0.01 else "no"), guide)
        best = next(row for row in table if row[-1] <= 0.01)
        self.assertEqual(best[:5], (5, 3, True, 40, 75))
        self.assertLessEqual(script["largest_false_alarm"](5, 2, True)[0], 0.02)
        for name in ("HOSTED.md", "reference/HOSTED.md", "reference/CI.md",
                     "examples/hosted/FIRST_REAL_RUN.md"):
            with open(os.path.join(HERE, name), encoding="utf-8") as fh:
                text = fh.read()
            self.assertIn("--n 5 --repeats 3", text, name)
            self.assertNotIn("--n 10 --repeats 5", text, name)


class ConfirmTest(Case):
    """The second test of a probe that differed."""

    def test_a_difference_that_comes_back(self):
        for shape in VERDICTS:
            for miss_by in ("off", "key") if hosted.PROVIDERS[shape].can_choose else (None,):
                with self.subTest((shape, miss_by)), StandIn(shape, "differs") as server:
                    folder = os.path.join(self.dir, "%s-%s" % (shape, miss_by))
                    more = ["--miss-by", miss_by] if miss_by else []
                    self.assertEqual(self.live(server, "--save", folder, *more), 1, self.text)
                    plan, s = self.report["plan"], self.report["summary"]
                    self.assertEqual(len(server.requests),
                                     plan["calls"] + plan["second_test_calls_at_most"])
                    self.assertEqual(self.report["spend"]["calls"], len(server.requests))
                    self.assertEqual((s["probes_differed_first"], s["probes_confirmed"],
                                      s["probes_diverged"]), (2, 2, 2))
                    for entry in self.report["probes"]:
                        again = entry["second_test"]
                        self.assertEqual(again["status"], "confirmed")
                        for role in ("miss", "hit"):
                            first, second = ([c["answer_sha256"] for c in e["calls"]
                                              if c["role"] == role] for e in (entry, again))
                            self.assertEqual(first, second)
                            self.assertEqual(len(second), 2)
                        self.assertEqual({c["cached_tokens"] for c in again["calls"]
                                          if c["role"] == "miss"}, {0})
                    self.assertIn("second test: CONFIRMED, the same two answers again", self.text)
                    self.assertIn("Second test: 2 of 2 probes that differed gave the same two "
                                  "answers again", self.text)
                    self.assertIn("This can still be chance", self.markdown())
                    self.assertIn("| register-1 | confirmed | 0, 0 |", self.markdown())
                    if miss_by == "key" or shape in ("deepseek", "compatible"):
                        field = FIREWORKS if shape == "compatible" else (
                            hosted.PROVIDERS[shape].isolation)
                        keys = [b[field] for _, _, b in server.requests]
                        self.assertEqual(len(set(keys)), 2 * 3 + 2 * 2)     # all caches are new
                    before = self.report
                    self.assertEqual(self.offline(shape, folder), 1, self.text)
                    for key in OfflineTest.KEYS:
                        self.assertEqual(self.report[key], before[key])

    def test_a_difference_that_does_not_come_back(self):
        with StandIn("anthropic", "differs-once") as server:
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--save", folder), 2, self.text)
            for _ in range(2):
                self.assertEqual(self.report["outcome"], "inconclusive")
                self.assertEqual(self.report["issues"], ["difference_not_confirmed"])
                words = ("A difference was seen once and did not come back. 2 of 2 valid probes "
                         "differed in the first test. In the second test: 2 without a difference. "
                         "This is no finding and no pass.")
                self.assertEqual(self.report["reason"], words)
                self.assertIn("NO VERDICT. " + words, self.text)
                self.assertIn(words, self.markdown())
                self.assertIn("second test: not confirmed, the hits gave the same answer as the "
                              "misses", self.text)
                self.assertIn("a higher --repeats", self.report["next_step"])
                s = self.report["summary"]
                self.assertEqual((s["probes_differed_first"], s["probes_confirmed"],
                                  s["probes_diverged"]), (2, 0, 0))
                for entry in self.report["probes"]:
                    self.assertEqual(entry["result"], "different")
                    self.assertEqual(entry["second_test"]["status"], "no_difference")
                    self.assertEqual(len(entry["second_test"]["calls"]), 5)
                self.assertEqual(self.offline("anthropic", folder), 2)
        with StandIn("anthropic", "differs-once") as server:
            self.assertEqual(self.live(server, "--no-confirm"), 1)
            self.assertEqual(len(server.requests), 12)
            self.assertIn("second test: off", self.text)
            self.assertIsNone(self.report["probes"][0]["second_test"])
            self.assertIsNone(self.report["summary"]["probes_confirmed"])

    def test_every_way_a_second_test_can_fail(self):
        # opening, miss, write, hit, miss, hit. Then miss, write, hit, miss, hit.
        base = {2: "no", 4: "yes", 5: "no", 6: "yes"}
        for name, answers, status, words in (
                ("back", ["no", "yes", "no", "yes"], "confirmed", None),
                ("same", ["no"] * 4, "no_difference", "did not come back"),
                ("turned", ["yes", "no", "yes", "no"], "other_answers", "was not confirmed"),
                ("hit", ["no", "maybe", "no", "maybe"], "other_answers", "was not confirmed"),
                ("miss", ["maybe", "yes", "maybe", "yes"], "other_answers", "was not confirmed"),
                ("vary", ["no", "yes", "yes", "yes"], "not_valid", "was not confirmed")):
            with self.subTest(name), StandIn("anthropic") as server:
                folder = os.path.join(self.dir, name)
                server.answers = dict(base)
                server.answers.update(zip((7, 9, 10, 11), answers))
                code = 1 if status == "confirmed" else 2
                self.assertEqual(self.live(server, "--n", 1, "--save", folder), code, self.text)
                for _ in range(2):
                    self.assertEqual(self.report["probes"][0]["second_test"]["status"], status)
                    if words:
                        self.assertIn("A difference was seen once and " + words,
                                      self.report["reason"])
                    self.assertEqual(self.offline("anthropic", folder), code)

    def test_a_failed_call_and_a_stop_in_the_second_test(self):
        for name, reply, status, stopped in (
                ("broken", (200, {}, b"not json"), "failed", False),
                ("refused", error("anthropic", 401, "authentication_error", "No"), "failed", True)):
            with self.subTest(name), StandIn("anthropic", "differs") as server:
                folder = os.path.join(self.dir, name)
                server.scripted[14] = reply     # the second call of the first second test
                self.assertEqual(self.live(server, "--save", folder), 2 if stopped else 1)
                for _ in range(2):
                    found = [e["second_test"]["status"] for e in self.report["probes"]]
                    self.assertEqual(found, [status, "not_run" if stopped else "confirmed"])
                    self.assertIn("request_failed", self.report["issues"])
                    if stopped:
                        self.assertIn("The run stopped early. A difference was seen once and was "
                                      "not confirmed. 2 of 2 valid probes differed in the first "
                                      "test. In the second test: 1 with a failed call, 1 not run.",
                                      self.report["reason"])
                        self.assertIn("Remove the cause and run it again", self.report["next_step"])
                    else:
                        self.assertIn("1 of the probes that differed was not confirmed and is not "
                                      "counted", self.text)
                        self.assertEqual(self.report["summary"]["probes_diverged"], 1)
                    self.offline("anthropic", folder)

    def test_a_model_that_changes_in_the_second_test(self):
        with StandIn("openai-chat", "differs") as server:
            changed = json.dumps(server.openai_chat({"model": "other"}, "x", 90, 0, 0, 1))
            server.scripted[8] = (200, {}, changed.encode("ascii"))
            self.assertEqual(self.live(server, "--n", 1), 2)
            self.assertIn("serving_identity_changed", self.report["issues"])

    def test_the_limits_hold_for_the_second_test(self):
        for option, value, calls in (("--max-calls", 12, 12), ("--max-calls", 14, 14),
                                     ("--max-calls", 17, 17), ("--max-calls", 22, 22),
                                     ("--max-output-tokens", 12 * 256, None)):
            with self.subTest((option, value)), StandIn("anthropic", "differs") as server:
                if calls is None:       # every answer is as long as its limit
                    server.patch["usage"] = None
                    server.reply = self.full(server.reply)
                code = self.live(server, option, value)
                room = (value if calls else 12) - 12
                self.assertEqual(len(server.requests), 12 + room)
                self.assertEqual(code, 1 if room >= 5 else 2, self.text)
                self.assertEqual("your limits leave room for %s%d of them" % (
                    "" if calls else "at least ", room) in self.text, room < 10)
                self.assertEqual("run_stopped" in self.report["issues"], room < 10)
                if code == 2:
                    self.assertIn("Raise %s and run it again" % option, self.report["next_step"])
                    self.assertNotIn("more probes", self.report["next_step"])
        with StandIn("anthropic", "differs") as server:     # short answers leave more room
            self.assertEqual(self.live(server, "--n", 1, "--max-output-tokens", 7 * 256), 1)
            self.assertIn("your limits leave room for at least 1 of them", self.text)
            self.assertEqual(len(server.requests), 11)
        with StandIn("anthropic") as server:       # nothing differs: nothing more is sent
            self.assertEqual(self.live(server, "--max-calls", 12), 0)
            self.assertEqual(len(server.requests), 12)
            self.assertIn("none if no probe differs", self.text)
            self.assertIn("not needed, no valid probe differed", self.markdown())

    @staticmethod
    def full(reply):
        def longest(body, number):
            data = reply(body, number)
            on = "cache_control" in body
            read = on and longest.seen.get(json.dumps(body["messages"]))
            if on:
                longest.seen[json.dumps(body["messages"])] = True
            data["usage"] = {"input_tokens": 10, "output_tokens": 256,
                             "cache_read_input_tokens": 90 if read else 0,
                             "cache_creation_input_tokens": 0 if read else 90}
            if not on or read:
                data["usage"]["input_tokens"] = 10 if read else 100
                data["usage"]["cache_creation_input_tokens"] = 0
            return data
        longest.seen = {}
        return longest

    def test_low_coverage_costs_no_second_test(self):
        with StandIn("anthropic") as server:
            server.answers = {2: "no", 4: "yes", 5: "no", 6: "yes", 8: "a", 11: "b"}
            self.assertEqual(self.live(server), 2)
            self.assertEqual(len(server.requests), 12)
            self.assertIn("low_coverage", self.report["issues"])
            self.assertIsNone(self.report["probes"][0]["second_test"])

    def test_no_second_test_where_no_miss_can_be_proven(self):
        with StandIn("gemini", "differs") as server:
            self.assertEqual(self.live(server, "--confirm"), 2)
            self.assertNotIn("second test", self.text)
            self.assertIs(self.report["confirm"], False)

    def test_offline_layout(self):
        with StandIn("anthropic", "differs") as server:
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--n", 1, "--save", folder), 1)
        again = os.path.join(folder, "probe-001", "confirm")
        self.assertEqual({n.split(".")[0] for n in os.listdir(again)},
                         {"miss-1", "miss-2", "write-1", "hit-1", "hit-2"})
        self.assertIs(self.read(os.path.join(folder, hosted.RUN_FILE))["confirm"], True)
        os.rename(again, os.path.join(self.dir, "away"))
        self.assertEqual(self.offline("anthropic", folder), 2)
        # The run file fixes the choice of the run, so --no-confirm is no way out here.
        self.assertIn("a folder confirm inside", self.report["next_step"])
        self.assertNotIn("--no-confirm", self.report["next_step"])
        os.rename(os.path.join(self.dir, "away"), again)
        self.assertEqual(self.offline("anthropic", folder, "--no-confirm"), 2)
        self.assertIn("says that the run was made with --confirm", self.text)
        os.remove(os.path.join(folder, hosted.RUN_FILE))
        self.assertEqual(self.offline("anthropic", folder), 1, self.text)
        # The second test must be about the same request.
        paths = glob.glob(os.path.join(again, "*.request.json"))
        kept = {p: self.read(p) for p in paths}
        for path in paths:
            hosted.write_text(path, json.dumps(dict(kept[path], max_tokens=1)))
        self.assertEqual(self.offline("anthropic", folder), 2)
        self.assertIn("the request is not the one of the first test", self.text)
        for path in paths:
            hosted.write_text(path, json.dumps(kept[path]))
        for kind in ("request", "response"):        # one hit is not enough
            os.rename(os.path.join(again, "hit-2.%s.json" % kind),
                      os.path.join(self.dir, "hit-2.%s.json" % kind))
        self.assertEqual(self.offline("anthropic", folder), 2)
        self.assertIn("only 1 hit call, 2 are needed", self.text)
        shutil.rmtree(again)
        self.assertEqual(self.offline("anthropic", folder), 2)
        self.assertIn("In the second test: 1 not run.", self.text)
        self.assertIn("hold no second test for 1 of these probes. Put its calls into a folder "
                      "confirm inside the folder of the probe, or use --no-confirm",
                      self.report["next_step"])
        self.assertEqual(self.offline("anthropic", folder, "--no-confirm"), 1)
        hosted.write_text(os.path.join(folder, "probe-001", "confirm"), "a file")
        self.assertEqual(self.offline("anthropic", folder), 2)
        self.assertIn("unexpected file name confirm", self.text)

    def test_a_run_file_from_before_the_second_test(self):
        with StandIn("anthropic", "differs") as server:
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--no-confirm", "--save", folder), 1)
        path = os.path.join(folder, hosted.RUN_FILE)
        run = self.read(path)
        del run["confirm"]
        hosted.write_text(path, json.dumps(run))
        self.assertEqual(self.offline("anthropic", folder), 1)
        self.assertEqual(self.offline("anthropic", folder, "--confirm"), 2)
        self.assertIn("made with --no-confirm", self.text)
        for value in ("yes", 1, None):
            hosted.write_text(path, json.dumps(dict(run, confirm=value)))
            self.assertEqual(self.offline("anthropic", folder), 2)
            self.assertIn("is damaged", self.text)

    def test_no_key_and_no_text_from_the_second_test(self):
        with StandIn("anthropic", "differs") as server:
            server.answer = "Header " + KEY + " and the check is done"
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--no-text", "--save", folder), 1)
            self.assertIn("Header", self.everything())      # only in the saved calls
            self.assert_no_key()
            shutil.rmtree(folder)
            self.assertNotIn("Header", self.everything())


class RepeatsTest(Case):
    def test_plan_limits_files_and_offline_agree(self):
        for shape in VERDICTS:
            for miss_by in ("off", "key") if hosted.PROVIDERS[shape].can_choose else (None,):
                for k in (2, 3, 5):
                    with self.subTest((shape, miss_by, k)), StandIn(shape) as server:
                        folder = os.path.join(self.dir, "%s-%s-%d" % (shape, miss_by, k))
                        more = ["--repeats", k, "--n", 1] + (
                            ["--miss-by", miss_by] if miss_by else [])
                        writes = miss_by == "off" or shape in ("anthropic", "bedrock")
                        calls = 1 + 2 * k + writes
                        self.assertEqual(self.live(server, "--max-calls", calls - 1, *more), 2)
                        self.assertIn("does not fit the limits", self.text)
                        self.assertEqual(server.connections, 0)
                        self.assertEqual(self.live(server, "--max-calls", calls, "--save", folder,
                                                   *more), 0, self.text)
                        self.assertEqual(len(server.requests), calls)
                        self.assertEqual(self.report["plan"]["calls"], calls)
                        self.assertEqual(self.report["repeats"], k)
                        self.assertIn("repeats: %d misses and %d hits" % (k, k), self.text)
                        sent = sum(len(json.dumps(b, ensure_ascii=False).encode("utf-8"))
                                   for _, _, b in server.requests)
                        self.assertLessEqual(sent, self.report["plan"]["input_tokens_upper_bound"])
                        names = {n.split(".")[0] for n in os.listdir(os.path.join(folder,
                                                                                  "probe-001"))}
                        self.assertEqual(names, {"opening"} | ({"write-1"} if writes else set()) | {
                            "%s-%d" % (role, i) for role in ("miss", "hit")
                            for i in range(1, k + 1)})
                        if not writes:
                            field = FIREWORKS if shape == "compatible" else (
                                hosted.PROVIDERS[shape].isolation)
                            keys = [b[field] for _, _, b in server.requests]
                            self.assertEqual(len(set(keys)), k + 1)
                            self.assertEqual(keys[1::2], keys[2::2])
                        before = self.report
                        self.assertEqual(self.offline(shape, folder), 0, self.text)
                        for key in OfflineTest.KEYS:
                            self.assertEqual(self.report[key], before[key])
                        os.remove(os.path.join(folder, hosted.RUN_FILE))
                        self.assertEqual(self.offline(shape, folder), 0, self.text)
                        self.assertEqual(self.report["repeats"], k)

    def test_one_call_that_varies_is_enough_to_refuse_the_probe(self):
        # opening, miss, write, hit, miss, hit, miss, hit
        for number, words in ((7, hosted.MISSES_VARY), (8, hosted.HITS_VARY)):
            with self.subTest(number), StandIn("anthropic", "differs") as server:
                server.answers = {number: "Something else."}
                self.assertEqual(self.live(server, "--n", 1, "--repeats", 3), 2)
                self.assertIn(words, self.report["probes"][0]["problems"])
                self.assertEqual(self.live(server, "--n", 1, "--repeats", 2), 1, self.text)

    def test_where_more_than_two_is_not_possible(self):
        for shape, argv in (("gemini", []), ("compatible", ["--no-field"]),
                            ("bedrock", ["--model", "amazon.nova-pro-v1:0"])):
            with self.subTest(shape), StandIn(shape) as server:
                self.assertEqual(self.live(server, "--repeats", 3, *argv), 2)
                self.assertIn("--repeats above 2 is not possible here", self.text)
                self.assertEqual(server.connections, 0)
                self.assertEqual(self.live(server, "--repeats", 2, *argv), 2)
                self.assertIn("repeats: 1 miss and 2 hits", self.text)
        for value in (1, 0, 6):
            self.assertEqual(self.command("--provider", "anthropic", "--model", "m", "--dry-run",
                                          "--repeats", value), 2)
            self.assertIn("--repeats must be between 2 and 5", self.text)

    def test_offline_number_of_repeats(self):
        with StandIn("anthropic") as server:
            folder = os.path.join(self.dir, "calls")
            self.assertEqual(self.live(server, "--repeats", 3, "--save", folder), 0)
        self.assertEqual(self.offline("anthropic", folder, "--repeats", "2"), 2)
        self.assertIn("says --repeats 3", self.text)
        path = os.path.join(folder, hosted.RUN_FILE)
        run = self.read(path)
        for value in (1, 6, True, "3", None):
            hosted.write_text(path, json.dumps(dict(run, repeats=value)))
            self.assertEqual(self.offline("anthropic", folder), 2)
            self.assertIn("is damaged", self.text)
        os.remove(path)
        for kind in ("request", "response"):
            os.remove(os.path.join(folder, "probe-001", "miss-2.%s.json" % kind))
        self.assertEqual(self.offline("anthropic", folder), 2)
        self.assertIn("only 2 miss calls, 3 are needed", self.text)
        self.assertEqual(self.offline("anthropic", folder, "--repeats", "2"), 0, self.text)


class OutputTest(Case):
    def test_no_text_keeps_answers_and_messages_out(self):
        with StandIn("anthropic", "differs") as server:
            self.assertEqual(self.live(server, "--no-text"), 1)
            self.assertNotIn("second look", self.everything())
            server.scripted["all"] = error("anthropic", 400, "invalid_request_error", "Private")
            self.live(server, "--no-text")
            self.assertNotIn("Private", self.everything())
            self.assertIn("invalid_request_error", self.text)

    def test_report_holds_no_full_answer_or_prompt(self):
        with StandIn("deepseek", "differs") as server:
            self.live(server)
            text = self.everything()
            self.assertNotIn("The total for this list is", text)
            self.assertNotIn("made-up register", text)

    def test_a_short_answer_is_in_the_json_unless_no_text(self):
        """The guide says so. The Markdown holds only the position."""
        with StandIn("anthropic", "differs") as server:
            server.answer = "and the check is done"
            self.live(server)
            self.assertEqual(self.report["probes"][0]["difference"]["miss"], server.answer)
            self.assertNotIn(server.answer, self.markdown())
            self.live(server, "--no-text")
            self.assertNotIn(server.answer, self.everything())

    def test_markdown(self):
        with StandIn("anthropic", "differs") as server:
            self.live(server)
        with open(os.path.join(self.dir, "report.md"), "rb") as fh:
            raw = fh.read()
        self.assertNotIn(b"\r", raw)
        text = raw.decode("utf-8")
        self.assertIn("**divergence** (exit 1)", text)
        self.assertIn("| register-1 | different | 0, 0 |", text)
        self.assertIn(cachecheck.CITATION, text)

    def test_options_that_do_not_fit(self):
        base = ["--provider", "anthropic", "--model", "m", "--dry-run"]
        for argv in (["--miss-by", "key"], ["--isolation-field", "x"], ["--max-calls", "0"],
                     ["--extra-body", '{"cache_control": {}}'], ["--extra-body", "[]"],
                     ["--extra-body", "{"], ["--temperature", "hot"], ["--retries", "99"],
                     ["--n", "11"], ["--n", "0"], ["--prompt-tokens", "0"], ["--timeout", "nan"],
                     ["--out", "a.md"], ["--probes", "absent.jsonl"],
                     ["--from-responses", "x"]):
            with self.subTest(argv):
                self.assertEqual(self.command(*(base + argv)), 2)
        for argv in (["--provider", "azure", "--model", "m"], ["--provider", "bedrock", "--model",
                     "m"], ["--provider", "bedrock", "--model", "m", "--region", "x/y"],
                     ["--provider", "compatible", "--model", "m"], ["--provider", "anthropic"]):
            with self.subTest(argv):
                self.assertEqual(self.command("--dry-run", *argv), 2)

    def test_extra_body_cannot_lift_the_limits(self):
        def plan(shape, extra, model="m"):
            return self.command("--provider", shape, "--model", model, "--base-url",
                                "https://example.com", "--dry-run", "--extra-body",
                                json.dumps(extra))
        common = ["max_tokens", "max_completion_tokens", "max_output_tokens", "n"]
        more = {"anthropic": ["tools"], "openai-chat": ["best_of"], "openai-responses": ["best_of"],
                "azure": ["best_of"], "deepseek": ["best_of"], "compatible": ["best_of"],
                "bedrock": ["inferenceConfig"], "gemini": ["generation_config", "agent",
                                                           "agent_config"]}
        for shape in SHAPES:
            for name in common + more[shape]:
                with self.subTest((shape, name)):
                    self.assertEqual(plan(shape, {name: 5}), 2, self.text)
                    self.assertIn("--extra-body cannot set " + name, self.text)
            self.assertEqual(plan(shape, {"zz_field": 1, "another": 2}), 0, self.text)
            self.assertIn("extra fields: another, zz_field. They are sent as they are, and what "
                          "they do is outside these bounds", self.text)
        self.assertIn("n", hosted.Bedrock.HIDDEN)       # the page of AI21 Jamba
        for name in hosted.Bedrock.HIDDEN:
            for inner in ({name: 5}, {"textGenerationConfig": {name: 5}}, {"x": [{name: 5}]}):
                self.assertEqual(plan("bedrock", {"additionalModelRequestFields": inner}), 2)
                self.assertIn("additionalModelRequestFields: " + name, self.text)
        self.assertEqual(plan("bedrock", {"additionalModelRequestFields": {
            "thinking": {"type": "disabled"}}}), 0)
        self.assertEqual(self.command("--provider", "anthropic", "--model", "m", "--dry-run"), 0)
        self.assertNotIn("extra fields", self.text)

    def test_key_in_the_new_places(self):
        with StandIn("anthropic") as server:
            for extra in ({KEY: 1}, {"metadata": {KEY: [KEY]}}):
                self.assertEqual(self.live(server, "--extra-body", json.dumps(extra), "--save",
                                           os.path.join(self.dir, str(len(str(extra))))), 0)
                self.assertIn("[key removed]", json.dumps(self.report["settings"]["extra_body"]))
                self.assert_no_key()
        with StandIn("bedrock") as server:
            arn = "arn:aws:bedrock:us-east-1:%s:application-inference-profile/ab" % ACCOUNT
            for i, stated in enumerate(("anthropic.claude-" + KEY, CLAUDE)):
                self.live(server, "--model", arn, "--profile-model", stated, "--repeats", 3,
                          "--save", os.path.join(self.dir, "b%d" % i))
                self.assert_no_key()

    def test_stated_model_behind_a_profile(self):
        arn = "arn:aws:bedrock:us-east-1:%s:application-inference-profile/abcdefghij12" % ACCOUNT
        note = "%s, was stated by the user. The address does not show it" % CLAUDE
        for kind, code in (("same", 0), ("differs", 1)):
            with self.subTest(kind), StandIn("bedrock", kind) as server:
                folder = os.path.join(self.dir, kind)
                self.assertEqual(self.live(server, "--model", arn), 2)
                self.assertNotIn("stated by the user", self.text)
                self.assertEqual(self.live(server, "--model", arn, "--profile-model", CLAUDE,
                                           "--save", folder), code, self.text)
                for _ in range(2):
                    self.assertIn(note, self.text)
                    self.assertIn(note, self.markdown())
                    self.assertEqual(self.report["profile_model_stated_by_user"], CLAUDE)
                    self.assertEqual(self.offline("bedrock", folder), code, self.text)
                self.assertNotIn(ACCOUNT, self.everything())
                self.assertEqual(self.offline("bedrock", folder, "--profile-model", "other"), 2)
                os.remove(os.path.join(folder, hosted.RUN_FILE))
                self.assertEqual(self.offline("bedrock", folder), 2)
                self.assertIn("no_miss_control", self.report["issues"])
                self.assertEqual(self.offline("bedrock", folder, "--profile-model", CLAUDE), code)
        with StandIn("bedrock") as server:
            for model, stated in (("amazon.nova-pro-v1:0", CLAUDE), (CLAUDE, CLAUDE)):
                self.assertEqual(self.live(server, "--model", model, "--profile-model", stated), 2)
                self.assertIn("--profile-model is only for", self.text)
            self.assertEqual(server.connections, 0)
            self.assertEqual(self.live(server, "--model", arn, "--profile-model",
                                       "amazon.nova-pro-v1:0"), 2)
            self.assertIn("no_miss_control", self.report["issues"])
        self.assertEqual(self.command("--provider", "anthropic", "--model", "m", "--profile-model",
                                      "x", "--dry-run"), 2)

    def test_bedrock_address_from_the_region(self):
        self.assertEqual(self.command("--provider", "bedrock", "--model", "m", "--region",
                                      "us-gov-west-1", "--dry-run"), 0)
        self.assertIn("https://bedrock-runtime.us-gov-west-1.amazonaws.com", self.text)

    def test_runs_as_a_file_with_the_exit_code_of_the_verdict(self):
        with StandIn("anthropic", "differs") as server:
            done = subprocess.run(
                [sys.executable, "-B", os.path.join(HERE, "hosted.py"), "--provider", "anthropic",
                 "--base-url", server.url, "--model", "m", "--key-env", ENV, "--n", "1",
                 "--prompt-tokens", "60", "--pause", "0", "--out", self.out, "--yes"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        self.text = done.stdout.decode("utf-8")
        self.assertEqual(done.returncode, 1, self.text)
        self.assert_no_key()


class FilesTest(unittest.TestCase):
    """The files of this command: syntax of Python 3.8, plain characters, LF."""

    def files(self):
        return ([os.path.join(HERE, n) for n in ("hosted.py", "test_hosted.py", "HOSTED.md",
                                               "reference/HOSTED.md")]
                + glob.glob(os.path.join(HERE, "examples", "hosted", "*.*")))

    def test_files(self):
        for path in self.files():
            with self.subTest(os.path.basename(path)), open(path, "rb") as fh:
                text = fh.read().decode("ascii")
                self.assertNotIn("\r", text)
                if path.endswith(".py"):
                    ast.parse(text, feature_version=(3, 8))

    def test_guide_names_every_page_and_option(self):
        with open(os.path.join(HERE, "reference", "HOSTED.md"), encoding="utf-8") as fh:
            guide = fh.read()
        for info in hosted.PROVIDERS.values():
            if info.page:
                self.assertIn(info.page, guide)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            hosted.main(["--help"])
        for option in set(re.findall(r"--[a-z][a-z-]+", out.getvalue())) - {"--help"}:
            self.assertIn(option, guide)


if __name__ == "__main__":
    if len(sys.argv) in (3, 4) and sys.argv[1] in SHAPES:
        kind = sys.argv[3] if len(sys.argv) == 4 else "same"
        if kind not in KINDS:
            sys.exit("KIND is one of " + ", ".join(KINDS))
        print("Stand-in for %s (%s) on port %s. Built from documentation. Not a real provider."
              % (sys.argv[1], kind, sys.argv[2]), flush=True)
        with contextlib.suppress(KeyboardInterrupt):
            StandIn(sys.argv[1], kind, int(sys.argv[2])).serve_forever()
    else:
        unittest.main()
