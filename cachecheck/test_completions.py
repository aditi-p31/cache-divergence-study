"""Plain completions: base models and servers without a chat template."""
import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer

try:
    from . import cachecheck
except ImportError:
    import cachecheck

FIELDS = {"model", "prompt", "temperature", "max_tokens", "seed"}


class PlainServer:
    """One token per character, and a cache of known starts, in blocks of 16.

    With cache_prompt it works like one llama.cpp slot: only the last text, any length.

    fields:  request fields it accepts, any other gives HTTP 400
    caching: keep the text of every reply for later requests
    diverge: a cached reply differs from a recomputed one
    counts:  report cached tokens
    scores:  report log probabilities, in the form "content" or "tokens"
    forgets_seed: a sampled reply differs each time
    """

    def __init__(self, fields=FIELDS, caching=True, diverge=False, counts=True, scores=None,
                 forgets_seed=False):
        self.scores, self.forgets_seed = scores, forgets_seed
        self.fields, self.caching, self.diverge, self.counts = fields, caching, diverge, counts
        self.known, self.calls = [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                extra = set(body) - outer.fields
                if self.path != "/v1/completions" or extra:
                    self.send(400, {"error": "unsupported: %s" % (sorted(extra) or self.path)})
                    return
                self.send(200, outer.answer(body))

            def send(self, code, payload):
                out = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.httpd.server_port
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def answer(self, body):
        self.calls.append(body)
        prompt, salt = body["prompt"], body.get("cache_salt")
        cached, block = 0, 16
        if "cache_prompt" in body:
            self.known, block = self.known[-1:], 1
        if self.caching and body.get("cache_prompt") is not False:
            for owner, text in self.known:
                if owner == salt:
                    cached = max(cached, len(os.path.commonprefix([text, prompt[:-1]])) // block * block)
        reply = " answer number %d." % (len(prompt) % 7)
        if self.forgets_seed and body["temperature"]:
            reply += " Draw %d." % len(self.calls)
        if self.diverge and cached:
            reply += " Changed."
        self.known.append((salt, prompt + reply[:-1]))
        usage = {"prompt_tokens": len(prompt), "completion_tokens": len(reply)}
        if self.counts:
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        value = -0.5 - (0.25 if cached else 0)
        logprobs = {None: None, "content": {"content": [{"token": c, "logprob": value} for c in reply]},
                    "tokens": {"tokens": list(reply), "token_logprobs": [value] * len(reply)}}[self.scores]
        return {"object": "text_completion", "usage": usage,
                "choices": [{"index": 0, "text": reply, "finish_reason": "stop", "logprobs": logprobs}]}

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class CompletionsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def server(self, **kw):
        s = PlainServer(**kw)
        self.addCleanup(s.close)
        return s

    def run_tool(self, *argv):
        out = os.path.join(self.tmp.name, "r.json")
        screen = io.StringIO()
        with redirect_stdout(screen):
            code = cachecheck.main(["--completions", "--max-tokens", "64", "--out", out] + list(argv))
        with open(out) as fh:
            return code, json.load(fh), screen.getvalue()

    def own(self, text):
        path = os.path.join(self.tmp.name, "own.jsonl")
        with open(path, "w") as fh:
            fh.write(text)
        return path

    def two(self, cached, plain, *extra):
        return self.run_tool("--mode", "two-servers", "--base-url", cached.url,
                             "--nocache-url", plain.url, "--model", "m", *extra)

    def test_llamacpp(self):
        for diverge, expected in ((False, 0), (True, 1)):
            s = self.server(fields=FIELDS | {"cache_prompt"}, diverge=diverge)
            code, report, out = self.run_tool("--base-url", s.url, "--n", "3")
            self.assertEqual((code, report["summary"]["probes_valid"]), (expected, 3), out)
            self.assertEqual(report["endpoint"], "completions")
            self.assertIn("mode: llamacpp (plain completions)", out)
            self.assertTrue(all("messages" not in b for b in s.calls))

    def test_one_server_with_salts(self):
        s = self.server(fields=FIELDS | {"cache_salt"}, diverge=True)
        code, report, out = self.run_tool("--mode", "one-server", "--base-url", s.url,
                                          "--model", "m", "--n", "2")
        self.assertEqual((code, report["summary"]["probes_valid"]), (1, 2), out)
        self.assertNotIn("cache_salt", report)

    def test_built_in_questions_are_labelled_and_turn_2_extends_turn_1(self):
        s = self.server(fields=FIELDS | {"cache_prompt"})
        self.run_tool("--base-url", s.url, "--n", "1")
        first, second = s.calls[0]["prompt"], s.calls[1]["prompt"]
        question, follow = cachecheck.PROBES[0]
        self.assertEqual(first, "Question: %s\nAnswer:" % question)
        answer = s.answer({"prompt": first})["choices"][0]["text"]
        self.assertEqual(second, first + answer + "\n\nQuestion: %s\nAnswer:" % follow)

    def test_own_text_goes_out_as_written(self):
        s = self.server(fields=FIELDS | {"cache_prompt"})
        path = self.own('{"turn1": "Once upon a time", "turn2": "\\nThen"}\n'
                        '{"messages": [{"role": "system", "content": "Be brief."},'
                        '{"role": "user", "content": "Hi"}], "followup": " Bye"}\n')
        code, _, out = self.run_tool("--base-url", s.url, "--probes", path)
        self.assertEqual(code, 0, out)
        prompts = [b["prompt"] for b in s.calls]
        self.assertEqual(prompts[0], "Once upon a time")
        self.assertRegex(prompts[1], r"^Once upon a time answer number \d\.\nThen$")
        self.assertEqual(cachecheck.plain_prompt(
            [{"role": r, "content": c} for r, c in (("system", "S"), ("user", "Q"), ("assistant", " A"),
                                                    ("user", " R"))], False), "S\n\nQ A R")
        self.assertEqual(prompts[6], "Be brief.\n\nHi")
        self.assertRegex(prompts[7], r"^Be brief\.\n\nHi answer number \d\. Bye$")

    def test_a_server_that_refuses_the_salt(self):
        cached, plain = self.server(diverge=True), self.server(caching=False)
        code, report, out = self.two(cached, plain, "--n", "2")
        self.assertEqual((code, report["summary"]["probes_failed"]), (2, 2))
        self.assertIn("cache_salt", out)
        code, report, out = self.two(cached, plain, "--n", "2", "--no-salt")
        self.assertEqual((code, report["summary"]["probes_valid"]), (1, 2), out)
        self.assertEqual(report["cache_salt"], "not sent")
        # Turn 1 once, turn 2 twice with the cache, and turn 2 twice without it.
        self.assertEqual((len(cached.calls), len(plain.calls)), (6, 4))

    def test_no_salt_notices_an_earlier_run_in_the_cache(self):
        cached, plain = self.server(), self.server(caching=False)
        self.assertEqual(self.two(cached, plain, "--n", "2", "--no-salt")[0], 0)
        code, _, out = self.two(cached, plain, "--n", "2", "--no-salt")
        self.assertEqual(code, 2)
        self.assertIn("turn 1 reused cached tokens", out)

    def test_a_server_without_cached_token_counts(self):
        cached = self.server(diverge=True, counts=False)
        plain = self.server(caching=False, counts=False)
        self.assertEqual(self.two(cached, plain, "--n", "2", "--no-salt")[0], 2)
        cached = self.server(diverge=True, counts=False)
        code, report, out = self.two(cached, plain, "--n", "2", "--no-salt", "--skip-hit-check")
        self.assertEqual(code, 1)
        self.assertIn("comparison of the texts only", out)
        self.assertEqual(report["summary"]["cache_use"], "not confirmed")

    def test_scores_that_move_under_the_same_text(self):
        for form in ("content", "tokens"):
            s = self.server(fields=FIELDS | {"cache_prompt", "logprobs"}, scores=form)
            code, report, out = self.run_tool("--base-url", s.url, "--n", "2", "--logprobs")
            self.assertEqual(code, 0, out)
            self.assertEqual(report["summary"]["scores"], {
                "probes_compared": 2, "probes_not_compared": 0, "tokens_compared": 34,
                "probes_moved": 2, "probes_moved_same_text": 2,
                "max_shift": 0.25, "max_shift_between_repeats": 0})
            self.assertIn("Token scores moved in 2 of 2, in 2 of them without a change in the text (34 tokens", out)
            self.assertIn("Largest move: 0.25 with the cache, 0 when", out)
            self.assertNotIn("scores", report["probes"][0]["cache_path"][0])

    def test_scores_stop_at_the_first_different_token(self):
        a, b = [("x", -1.0), ("y", -2.0), ("z", -9.0)], [("x", -1.5), ("q", -2.0), ("z", -1.0)]
        self.assertEqual(cachecheck.score_shift(a, b), {"tokens_compared": 1, "max": 0.5})
        self.assertEqual(cachecheck.score_shift(a[1:], b[1:]), {"tokens_compared": 0, "max": None})

    def test_a_server_without_scores(self):
        s = self.server(fields=FIELDS | {"cache_prompt", "logprobs"})
        code, _, out = self.run_tool("--base-url", s.url, "--n", "1", "--logprobs")
        self.assertEqual(code, 0)
        self.assertIn("Token scores: not available", out)
        for bad in ({}, {"logprobs": {}}, {"logprobs": {"content": [3]}},
                    {"logprobs": {"tokens": ["a"], "token_logprobs": [None]}}):
            self.assertIsNone(cachecheck.token_scores(bad, None))

    def scored(self, change):
        """One conversation, with a change to the reply number that is given to `change`."""
        s = self.server(fields=FIELDS | {"cache_prompt", "logprobs"}, scores="tokens")
        plain = s.answer

        def answer(body):
            reply = plain(body)
            change(len(s.calls), body, reply["choices"][0]["logprobs"])
            return reply
        s.answer = answer
        _, report, out = self.run_tool("--base-url", s.url, "--n", "1", "--logprobs")
        return report["summary"]["scores"], out

    def test_scores_that_are_not_complete_are_not_compared(self):
        def short(number, body, scores):
            del scores["token_logprobs"][1:]

        def few(number, body, scores):
            del scores["token_logprobs"][3:], scores["tokens"][3:]

        def other_repeat(number, body, scores):
            if number in (4, 6):
                scores["tokens"][0] = "?"
        for change in (short, few, other_repeat):
            scores, out = self.scored(change)
            self.assertEqual((scores["probes_compared"], scores["probes_not_compared"]), (0, 1))
            self.assertIn("Token scores: not available", out)
            self.assertNotIn("Largest move", out)

    def test_a_very_small_move_is_shown(self):
        def tiny(number, body, scores):
            scores["token_logprobs"] = [-0.5 - 1e-6 * body["cache_prompt"]] * len(scores["tokens"])
        self.assertIn("Largest move: 1e-06 with the cache, 0 when", self.scored(tiny)[1])

    def test_your_files_are_kept(self):
        s = self.server(fields=FIELDS | {"cache_prompt"})
        text = '{"turn1": "Once upon a time", "turn2": " Then"}\n'
        path = self.own(text)
        same = {"symbolic": os.path.join(self.tmp.name, "s.json"), "hard": os.path.join(self.tmp.name, "h.json")}
        os.symlink(path, same["symbolic"])
        os.link(path, same["hard"])
        notes = os.path.join(self.tmp.name, "notes.json")
        with open(notes, "w") as fh:
            fh.write('{"tool": "mine"}')
        for out in (path, same["symbolic"], same["hard"], notes, self.tmp.name, ""):
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
                cachecheck.main(["--completions", "--base-url", s.url, "--probes", path, "--out", out])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("Nothing was changed", err.getvalue())
        self.assertEqual(s.calls, [])
        with open(path) as fh, open(notes) as other:
            self.assertEqual((fh.read(), other.read()), (text, '{"tool": "mine"}'))

    def test_an_earlier_report_is_kept_under_the_default_name(self):
        s = self.server(fields=FIELDS | {"cache_prompt"})
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        os.chdir(self.tmp.name)
        run = ["--completions", "--base-url", s.url, "--n", "1", "--seed"]
        for seed in ("1", "2", "3"):
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cachecheck.main(run + [seed]), 0)
            self.assertEqual("was kept as" in out.getvalue(), seed != "1")
        os.chdir(here)
        seeds = {}
        for name in os.listdir(self.tmp.name):
            with open(os.path.join(self.tmp.name, name)) as fh:
                seeds[name] = json.load(fh)["seed"]
        self.assertEqual((seeds.pop("cachecheck_report.json"), sorted(seeds.values())), (3, [1, 2]))

    def test_a_named_report_is_replaced_and_a_file_that_appears_is_kept(self):
        s = self.server(fields=FIELDS | {"cache_prompt"})
        self.assertEqual(self.run_tool("--base-url", s.url, "--n", "1", "--seed", "1")[1]["seed"], 1)
        self.assertEqual(self.run_tool("--base-url", s.url, "--n", "1", "--seed", "2")[1]["seed"], 2)
        self.assertEqual(os.listdir(self.tmp.name), ["r.json"])
        out, plain = os.path.join(self.tmp.name, "late.json"), s.answer

        def answer(body):
            with open(out, "w") as fh:
                fh.write("mine")
            return plain(body)
        s.answer = answer
        with redirect_stdout(io.StringIO()) as screen, redirect_stderr(io.StringIO()):
            cachecheck.main(["--completions", "--base-url", s.url, "--n", "1", "--out", out])
        with open(out) as fh:
            self.assertEqual(fh.read(), "mine")
        draft = screen.getvalue().split("Report written to ")[1].split("\n")[0]
        with open(draft) as fh:
            self.assertEqual(json.load(fh)["summary"]["probes_valid"], 1)

    def test_two_addresses_of_one_server(self):
        port = ":8000"
        for a, b in (("http://127.0.0.1", "http://localhost"), ("http://[::1]", "http://127.0.0.1"),
                     ("http://gpu", "http://GPU")):
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                cachecheck.main(["--mode", "two-servers", "--skip-hit-check", "--base-url", a + port + "/",
                                 "--nocache-url", b + port])
            self.assertIn("are the same server", err.getvalue())
        self.assertFalse(cachecheck.same_server("http://127.0.0.1:8000", "http://127.0.0.1:8100"))

    def test_the_text_comparison_does_not_hide_what_the_server_reports(self):
        cold, plain = self.server(caching=False), self.server(caching=False)
        code, report, out = self.two(cold, plain, "--n", "2", "--no-salt", "--skip-hit-check")
        self.assertEqual((code, report["summary"]["cache_use"]), (2, "none reported"), out)
        self.assertIn("0 of 2 answers were different", out)
        self.assertIn("For 2 of them the server reported no cache hit", out)
        # Both servers reuse a cache, so there is no answer without it.
        code, report, out = self.two(self.server(), self.server(), "--n", "2", "--no-salt", "--skip-hit-check")
        self.assertEqual((code, report["summary"]["probes_valid"]), (2, 0), out)
        self.assertIn("recompute path reused", out)
        code, report, out = self.two(self.server(), plain, "--n", "2", "--no-salt")
        self.assertEqual((code, report["summary"]["cache_use"]), (0, "confirmed"), out)

    def test_shared_report(self):
        cached, plain = self.server(diverge=True), self.server(caching=False)
        code, report, _ = self.two(cached, plain, "--n", "2", "--no-salt", "--share-only")
        self.assertEqual((code, report["endpoint"], report["cache_salt"]),
                         (1, "completions", "not sent"))

    def test_sampled_answers(self):
        for diverge, expected in ((False, 0), (True, 1)):
            s = self.server(fields=FIELDS | {"cache_prompt"}, diverge=diverge)
            code, report, out = self.run_tool("--base-url", s.url, "--n", "2", "--temperature", "0.7")
            self.assertEqual((code, report["temperature"]), (expected, 0.7), out)
            self.assertEqual({(b["temperature"], b["seed"]) for b in s.calls}, {(0.7, 42)})
            self.assertIn("seed: 42, temperature: 0.7, hit check: on", out)
            self.assertNotIn("may not use the seed", out)

    def test_a_server_that_ignores_the_seed_gives_no_verdict(self):
        s = self.server(fields=FIELDS | {"cache_prompt"}, forgets_seed=True)
        code, report, out = self.run_tool("--base-url", s.url, "--n", "2", "--temperature", "1")
        self.assertEqual((code, report["summary"]["probes_valid"]), (2, 0))
        self.assertIn("may not use the seed", out)
        code, report, out = self.run_tool("--base-url", s.url, "--n", "2", "--temperature", "0")
        self.assertEqual(code, 0, out)
        self.assertNotIn("temperature", report)
        self.assertNotIn("temperature", out)
        self.assertIs(type(s.calls[-1]["temperature"]), int)

    def test_a_chat_reply_is_not_a_plain_completion(self):
        for bad in ({"choices": []}, {"choices": [{"text": 3}]}, [],
                    {"choices": [{"text": "a", "message": {"content": "a"}}]},
                    {"object": "chat.completion", "choices": [{"text": "a"}]}):
            with self.assertRaises(cachecheck.RequestError):
                cachecheck.as_chat(bad)

    def test_settings_that_do_not_fit(self):
        base = ["--base-url", "http://127.0.0.1:9"]
        private = ["--share-only", "--private-manifest", "x", "--model-sha256", "0" * 64]
        for extra in (["--no-salt"], ["--no-salt", "--mode", "one-server"],
                      ["--completions"] + private, ["--logprobs", "--share-only"],
                      ["--temperature", "0.5"] + private, ["--temperature", "2.1"],
                      ["--temperature", "nan"], ["--temperature", "-1"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                cachecheck.main(base + extra)
            self.assertEqual(stop.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
