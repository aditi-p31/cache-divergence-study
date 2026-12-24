"""The front door: one word finds the server, and every older command still works."""
import contextlib
import io
import json
import os
import re
import sys
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import patch

import cachecheck as cc
import check
import local_runtime

LLAMA = {"/props": {"total_slots": 1, "build_info": "b10434-7e4c0a968", "default_generation_settings": {}},
         "/v1/models": {"data": [{"id": "m.gguf", "owned_by": "llamacpp"}]}}
VLLM = {"/version": {"version": "0.33.0"}, "/v1/models": {"data": [{"id": "Qwen/Q", "owned_by": "vllm"}]}}
SGLANG = {"/v1/models": {"data": [{"id": "Qwen/Q", "owned_by": "sglang"}]}}
OLLAMA = {"/api/version": {"version": "0.40.25"},
          "/api/tags": {"models": [{"name": "qwen3:4b"}, {"name": "nomic-embed-text:latest"}]},
          "/v1/models": {"data": [{"id": "qwen3:4b", "owned_by": "library"}]}}
STUDIO = {"/api/v0/models": {"data": [{"id": "a"}]},
          "/v1/models": {"data": [{"id": "a", "owned_by": "organization_owner"}, {"id": "text-embedding-b"}]}}
OTHER = {"/v1/models": {"data": [{"id": "x", "owned_by": "me"}, {"id": "y", "owned_by": "me"}]}}


class Pages(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.seen.append((self.path, self.headers.get("Authorization")))
        page = self.server.pages.get(self.path)
        code = self.server.code or (200 if page is not None else 404)
        raw = json.dumps(page or {"error": "no"}).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@contextlib.contextmanager
def server(pages, code=None):
    with HTTPServer(("127.0.0.1", 0), Pages) as http:
        http.pages, http.code, http.seen = pages, code, []
        thread = Thread(target=http.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield http
        finally:
            http.shutdown()
            thread.join()


def run(*argv, ports=()):
    out, err, calls = io.StringIO(), io.StringIO(), []

    def called(name):
        return lambda options, *parser: calls.append((name, options)) or 0

    with patch.object(cc, "main", called("probe")), patch.object(local_runtime, "main", called("local")), \
         patch.object(check, "PORTS", tuple((p, "") for p in ports)), \
         patch.dict(os.environ), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        os.environ.pop("CACHECHECK_API_KEY", None)
        code = check.main(list(argv))
    return code, calls, out.getvalue(), err.getvalue()


class Check(unittest.TestCase):
    def options(self, pages, *more):
        with server(pages) as http:
            url = "http://127.0.0.1:%d" % http.server_port
            code, calls, out, err = run(url, *more)
        self.assertEqual((code, len(calls)), (0, 1), err)
        return calls[0][0], [a.replace(url, "URL") for a in calls[0][1]], err

    def test_each_server_gets_its_own_test(self):
        for pages, name, wanted in (
                (LLAMA, "probe", ["--base-url", "URL"]),
                (VLLM, "probe", ["--mode", "one-server", "--base-url", "URL", "--model", "Qwen/Q"]),
                (SGLANG, "probe", ["--mode", "one-server", "--base-url", "URL", "--model", "Qwen/Q"]),
                (OLLAMA, "local", ["--base-url", "URL", "--model", "qwen3:4b"]),
                (STUDIO, "local", ["--runtime", "openai-compatible", "--base-url", "URL", "--model", "a",
                                   "--unload-call", "lmstudio"])):
            with self.subTest(wanted=wanted):
                self.assertEqual(self.options(pages)[:2], (name, wanted))

    def test_other_options_reach_the_test(self):
        got = self.options(LLAMA, "--max-tokens", "120", "--n", "4", "--logprobs", "--out", "r.json")[1]
        self.assertEqual(got, ["--base-url", "URL", "--n", "4", "--out", "r.json", "--max-tokens", "120", "--logprobs"])

    def test_the_value_of_an_option_is_not_the_address(self):
        with server(LLAMA) as http:
            code, calls, _, _ = run("--max-tokens", "120", "--seed", "8", ports=[http.server_port])
        self.assertEqual((code, calls[0][1][2:]), (0, ["--max-tokens", "120", "--seed", "8"]))
        self.assertEqual(check.split_address(["--nocache-url", "http://b:1"]), (None, ["--nocache-url", "http://b:1"]))
        self.assertEqual(check.split_address(["--seed", "8", "http://b:1"]), ("http://b:1", ["--seed", "8"]))

    def test_addresses_people_copy(self):
        for text in ("8000", "127.0.0.1:8000", "http://127.0.0.1:8000/", "http://127.0.0.1:8000/v1",
                     "http://127.0.0.1:8000/v1/chat/completions"):
            self.assertEqual(check.address(text), "http://127.0.0.1:8000")
        self.assertEqual(check.address("https://host/route/v1"), "https://host/route")
        for text in ("ftp://a", "http://", "http://user:secret@host", "http://a:99999999"):
            with self.assertRaises(check.Stop) as stop:
                check.address(text)
            self.assertNotIn("secret", str(stop.exception))

    def test_nothing_found_and_two_found(self):
        code, calls, _, err = run()
        self.assertEqual((code, calls), (2, []))
        self.assertIn("vllm serve", err)
        with server(LLAMA) as a, server(VLLM) as b:
            code, calls, _, err = run(ports=[a.server_port, b.server_port])
        self.assertEqual((code, calls), (2, []))
        self.assertRegex(err, r"check http://127.0.0.1:%d +vLLM 0.33.0" % b.server_port)

    def test_several_models_need_a_choice(self):
        with server(OTHER) as http:
            code, calls, _, err = run(str(http.server_port))
            self.assertEqual((code, calls), (2, []))
            self.assertIn("--model y", err)
            self.assertEqual(run(str(http.server_port), "--model", "y")[1][0][1][-2:], ["--model", "y"])

    def test_no_request_to_a_paid_api(self):
        with patch.object(check, "ask", side_effect=AssertionError):
            for url in ("https://api.openai.com/v1", "https://api.anthropic.com", "https://me.openai.azure.com",
                        "https://generativelanguage.googleapis.com", "https://openrouter.ai/api/v1"):
                code, calls, _, err = run(url)
                self.assertEqual((code, calls), (2, []))
                self.assertIn("hosted", err)

    def test_another_machine_must_be_a_known_server(self):
        with patch.object(check, "identify", return_value=dict(name="Ollama", version=None, models=["a"])):
            self.assertEqual(run("http://box:11434")[:2], (2, []))
        with patch.object(check, "identify", return_value=dict(name="vLLM", version=None, models=["a"])):
            self.assertEqual(run("http://box:8000")[0], 0)

    def test_key_is_sent_only_to_the_named_server_and_never_shown(self):
        with server(VLLM) as http:
            code, calls, out, err = run(str(http.server_port), "--api-key", "topsecret")
            self.assertEqual(calls[0][1][-2:], ["--api-key", "topsecret"])
            self.assertNotIn("topsecret", out + err)
            self.assertEqual({key for _, key in http.seen}, {"Bearer topsecret"})
            http.seen.clear()
            run("--api-key", "topsecret", ports=[http.server_port])
            self.assertEqual({key for _, key in http.seen}, {None})
        with server(VLLM, code=401) as http:
            self.assertIn("--api-key", run(str(http.server_port))[3])
            # Found by the search: name the server first. Never guess its test.
            code, calls, _, err = run("--api-key", "topsecret", "--model", "m", ports=[http.server_port])
            self.assertEqual((code, calls), (2, []))
            self.assertIn("check http://127.0.0.1:%d --api-key KEY" % http.server_port, err)
            self.assertNotIn("topsecret", err)

    def test_a_shortened_key_option_is_refused(self):
        with server(VLLM) as http, self.assertRaises(SystemExit) as stop, \
             contextlib.redirect_stderr(io.StringIO()) as err:
            check.main([str(http.server_port), "--api-k", "topsecret", "--dry-run"])
        self.assertEqual(stop.exception.code, 2)
        self.assertNotIn("topsecret", err.getvalue())
        self.assertEqual(http.seen, [])

    def test_a_mistake_gets_one_line(self):
        for argv in (["--n", "0"], ["--probes", "missing.jsonl"], ["--colour", "red"]):
            with server(LLAMA) as http, self.assertRaises(SystemExit) as stop, \
                 contextlib.redirect_stderr(io.StringIO()) as err:
                check.main([str(http.server_port)] + argv)
            self.assertEqual(stop.exception.code, 2)
            text = err.getvalue().split("\n\n")[-1]
            self.assertLessEqual(len(text.splitlines()), 2, text)
            self.assertIn("check --help", text)

    def test_port_and_report_names(self):
        with server(LLAMA) as http:
            self.assertEqual(run("--port", str(http.server_port))[0], 0)
        self.assertIn("compare", run(__file__)[3])
        self.assertEqual(check.address("http://0.0.0.0:8000"), "http://127.0.0.1:8000")

    def test_dry_run_sends_no_question_and_shared_reports_stay_private(self):
        with server(VLLM) as http:
            code, calls, out, _ = run(str(http.server_port), "--dry-run")
            self.assertEqual((code, calls), (0, []))
            self.assertIn("Full command: llm-cachecheck --mode one-server", out)
            code, calls, out, err = run(str(http.server_port), "--share-only", "--out", "-")
            self.assertEqual((code, out, err), (0, "", ""))
            self.assertIn("--share-only", calls[0][1])
        with server(OTHER) as http:
            err = run(str(http.server_port), "--share-only", "--out", "-")[3]
            self.assertEqual(err, "Cannot start. Run it once without --share-only to see why.\n")


class FrontDoor(unittest.TestCase):
    def main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(cc, "__package__", "llm_cachecheck"), contextlib.redirect_stdout(out), \
             contextlib.redirect_stderr(err):
            code = cc.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_first_screen_is_short(self):
        code, out, _ = self.main()
        self.assertEqual(code, 2)
        self.assertLessEqual(len(out.splitlines()), 12)
        self.assertEqual(re.findall(r"(?m)^  llm-cachecheck (\S+)", out), ["demo", "check", "compare", "replay"])
        self.assertEqual(self.main("--help")[:2], (0, out))

    def test_an_address_alone_means_check(self):
        for word in ("8000", "http://127.0.0.1:8000", "localhost:8000"):
            with patch.object(cc, "_run_command", return_value=0) as command:
                self.main(word, "--n", "3")
            command.assert_called_once_with("check", [word, "--n", "3"])

    def test_a_typing_mistake_gets_a_hint(self):
        code, _, err = self.main("comapre")
        self.assertEqual(code, 2)
        self.assertIn("Did you mean compare?", err)

    def test_old_options_still_start_the_probe(self):
        with patch.object(cc, "run_cli", return_value=0) as old:
            self.main("--base-url", "http://x")
        old.assert_called_once()


if __name__ == "__main__":
    unittest.main()
