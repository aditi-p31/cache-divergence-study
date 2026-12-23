"""Tests for the log converter, on real logs with made-up content.

examples/request_logs/README.md says how and with which versions they were made.
"""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

import log_convert
import replay

HERE = Path(__file__).resolve().parent
LOGS = HERE / "examples" / "request_logs"
# Plain replies, then replies with the fields of vLLM 0.35.0 and of llama.cpp v1.2.0.
SESSIONS = tuple("%s-%s%s" % (provider, shape, kind) for shape in ("", "vllm-", "llamacpp-")
                 for provider in ("openai", "hosted_vllm") for kind in ("plain", "tool"))


def lines(name):
    return (LOGS / name).read_text(encoding="utf-8").splitlines()


class LogConvert(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log, self.out = self.root / "log.jsonl", self.root / "trace.jsonl"

    def cli(self, code, log, *extra):
        out, err = StringIO(), StringIO()
        with patch("socket.socket", side_effect=AssertionError("unexpected connection")), \
                redirect_stdout(out), redirect_stderr(err):
            actual = log_convert.main(list(map(str, (log, "--out", self.out) + extra)))
        self.assertEqual(err.getvalue(), "")
        first, _, rest = out.getvalue().partition("\n")
        report = json.loads(first)
        self.assertEqual((actual, report["exit_code"]), (code, code), report)
        for private in ("PRIVATE", "season", "A12", "lookup_order", "Shipped", "made-up"):
            self.assertNotIn(private, out.getvalue())
        return report, rest

    def convert(self, session, log=LOGS / "litellm_calls.jsonl", expected=3):
        return self.cli(0, log, "--session", session, "--expected", expected, "--target", 2)

    def refuse(self, reason, log, *extra, expected=3):
        report, rest = self.cli(2, log, "--expected", expected, "--target", 2, *extra)
        self.assertEqual((report["reason"], rest), (reason, ""))
        self.assertFalse(self.out.exists())
        return report

    def rows(self, session="openai-plain"):
        rows = [json.loads(line) for line in lines("litellm_calls.jsonl")]
        return [r for r in rows if r["standard_logging_object"]["trace_id"] == session]

    def save(self, rows):
        self.log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return self.log

    def test_requests_and_answers_equal_what_the_server_received_and_sent(self):
        sent, answers = lines("litellm_sent.jsonl"), lines("litellm_answers.jsonl")
        self.assertEqual((len(sent), len(answers)), (3 * len(SESSIONS),) * 2)
        for i, session in enumerate(SESSIONS):
            with self.subTest(session=session):
                self.convert(session)
                rows = [json.loads(x) for x in self.out.read_text(encoding="utf-8").splitlines()]
                for row, raw, answer in zip(rows, sent[3 * i:], answers[3 * i:]):
                    # Same values, same field order. Text compared after one encoding.
                    self.assertEqual(replay._encode(row["request"]),
                                     replay._encode(json.loads(raw)))
                    self.assertEqual(row["response"], json.loads(answer))
                    if session.startswith("openai"):
                        # This client uses the compact encoding, so even the bytes match.
                        self.assertEqual(replay._encode(row["request"]).decode("utf-8"), raw)
                self.out.unlink()

    def test_replay_import_accepts_every_session(self):
        for session in SESSIONS:
            with self.subTest(session=session):
                report, rest = self.convert(session)
                self.assertEqual((report["import_status"], report["history_status"],
                                  report["requests"], report["hidden_retries"]),
                                 ("valid_trace", "append_only", 3, "none_seen"))
                words = shlex.split(rest)
                self.assertEqual(words[:4], ["Next:", "python3", str(HERE / "replay.py"), "import"])
                out = StringIO()
                with redirect_stdout(out):
                    self.assertEqual(replay.main(words[3:]), 0)
                self.assertEqual(json.loads(out.getvalue())["status"], "plan_written")
                self.out.unlink()
                Path(words[words.index("--out") + 1]).unlink()

    def test_the_import_check_uses_the_parser_of_replay(self):
        """An option that replay.py adds later gets its default from that parser."""
        seen, real = [], replay._import_trace

        def check(args):
            seen.append(getattr(args, "command", None))
            return real(args)

        with patch.object(replay, "_import_trace", check):
            self.convert(SESSIONS[0])
        self.assertEqual(seen, ["import"])

    def test_printed_command_works_in_any_folder(self):
        folder = self.root / "an other folder"
        folder.mkdir()
        done = subprocess.run(
            [sys.executable, "-B", str(HERE / "log_convert.py"), str(LOGS / "litellm_calls.jsonl"),
             "--session", "openai-tool", "--expected", "3", "--target", "2", "--out", "my trace.jsonl"],
            cwd=str(folder), stdout=subprocess.PIPE)
        self.assertEqual(done.returncode, 0)
        words = shlex.split(done.stdout.decode("utf-8").splitlines()[1])
        self.assertEqual(words[:2], ["Next:", "python3"])
        done = subprocess.run([sys.executable, "-B"] + words[2:], cwd=str(self.root), stdout=subprocess.PIPE)
        self.assertEqual((done.returncode, json.loads(done.stdout.decode("utf-8"))["status"]),
                         (0, "plan_written"))

    def test_printed_command_works_for_a_name_that_starts_with_a_dash(self):
        done = subprocess.run(
            [sys.executable, "-B", str(HERE / "log_convert.py"), str(LOGS / "litellm_calls.jsonl"),
             "--session", "openai-tool", "--expected", "3", "--target", "2", "--out=-t.jsonl"],
            cwd=str(self.root), stdout=subprocess.PIPE)
        self.assertEqual(done.returncode, 0)
        words = shlex.split(done.stdout.decode("utf-8").splitlines()[1])
        done = subprocess.run([sys.executable, "-B"] + words[2:], cwd=str(self.root), stdout=subprocess.PIPE)
        self.assertEqual((done.returncode, json.loads(done.stdout.decode("utf-8"))["status"]),
                         (0, "plan_written"))

    def test_installed_command_that_is_not_on_the_path(self):
        for found, words in (("/x/llm-cachecheck-replay", ["llm-cachecheck-replay"]),
                             (None, [sys.executable, "-m", "llm_cachecheck.replay"])):
            with patch.object(log_convert, "__package__", "llm_cachecheck"), \
                    patch.object(log_convert.shutil, "which", return_value=found):
                _, rest = self.convert("openai-plain")
            self.assertEqual(shlex.split(rest)[1:len(words) + 2], words + ["import"])
            self.out.unlink()

    def test_output_is_private_and_never_overwritten(self):
        self.convert("openai-tool")
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.out.stat().st_mode), 0o600)
        before = self.out.read_bytes()
        report, _ = self.cli(2, LOGS / "litellm_calls.jsonl", "--session", "openai-plain",
                             "--expected", 3, "--target", 2)
        self.assertEqual(report["reason"], "output_file_exists")
        self.assertEqual(self.out.read_bytes(), before)

    def test_real_calls_that_are_refused(self):
        for session, reason in (("streamed", "streamed_call"), ("failed", "failed_call"),
                                ("cached", "answer_from_litellm_cache"),
                                ("embedding", "not_a_chat_completion"),
                                ("retried", "failed_call"), ("redacted", "content_redacted")):
            with self.subTest(session=session):
                self.refuse(reason, LOGS / "litellm_refused.jsonl", "--session", session)
        self.assertNotIn("PRIVATE", next(
            x for x in lines("litellm_refused.jsonl") if '"trace_id": "redacted"' in x))
        # LiteLLM's num_retries. The log has two rows, and the server got three requests.
        report = self.refuse("retried_call", LOGS / "litellm_refused.jsonl",
                             "--session", "num-retries", expected=2)
        self.assertEqual(report["line"], 11)
        # The application sent LiteLLM's answer object with provider_specific_fields.
        report = self.refuse("unsupported_assistant_field", LOGS / "litellm_refused.jsonl",
                             "--session", "appended-object", expected=2)
        self.assertEqual(report["position"], 2)
        # The first retry again, from a log that has only the successful attempts.
        rows = [json.loads(line) for line in lines("litellm_refused.jsonl")]
        done = [r for r in rows if r["standard_logging_object"]["status"] == "success"]
        self.refuse("retried_call", self.save(done), "--session", "retried")

    def test_payload_without_the_sent_body_is_refused(self):
        log = LOGS / "litellm_payload.jsonl"
        self.assertEqual(self.refuse("sent_body_not_recorded", log)["line"], 1)
        # Why: in all three real calls the payload differs from what was sent.
        for line, raw in zip(lines("litellm_payload.jsonl"), lines("litellm_payload_sent.jsonl")):
            payload = json.loads(line)
            guess = dict(model=payload["model"], messages=payload["messages"],
                         **payload["model_parameters"])
            self.assertNotEqual(guess, json.loads(raw))
        rows = self.rows()
        rows[1]["sent_body"] = None
        self.refuse("sent_body_not_recorded", self.save(rows))
        rows = self.rows()
        rows[1]["answer"] = None
        self.refuse("answer_not_recorded", self.save(rows))

    def test_opentelemetry_spans_are_refused(self):
        for name in ("otel_spans.jsonl", "otel_default_spans.jsonl"):
            self.refuse("opentelemetry_spans_lose_request_parts", LOGS / name)
        self.refuse("opentelemetry_spans_lose_request_parts", self.save([{"resourceSpans": []}]))
        # Why: each pair of requests differs, and its two spans do not.
        spans = [json.loads(x)["attributes"] for x in lines("otel_pairs_spans.jsonl")]
        sent = [json.loads(x) for x in lines("otel_pairs_sent.jsonl")]
        self.assertEqual((len(spans), len(sent)), (10, 10))
        for attributes in spans:
            del attributes["gen_ai.response.id"]
        for i in range(0, 10, 2):
            self.assertNotEqual(sent[i], sent[i + 1])
            self.assertEqual(spans[i], spans[i + 1])

    def test_sessions(self):
        self.assertEqual(self.refuse("mixed_sessions", LOGS / "litellm_calls.jsonl")["line"], 4)
        self.refuse("session_not_found", LOGS / "litellm_calls.jsonl", "--session", "other")
        rows = self.rows()
        self.cli(0, self.save(rows), "--expected", 3, "--target", 2)
        self.out.unlink()
        rows[2]["standard_logging_object"]["trace_id"] = None
        self.refuse("missing_session_id", self.save(rows))
        # With request correlation on, session_id is the session and trace_id is not.
        rows = self.rows()
        for row in rows:
            row["standard_logging_object"].update(session_id="s", trace_id="t")
        self.cli(0, self.save(rows), "--session", "s", "--expected", 3, "--target", 2)
        self.out.unlink()
        self.refuse("ambiguous_session", self.log, "--session", "t")
        rows[2]["standard_logging_object"].update(session_id="", trace_id="s")
        self.refuse("ambiguous_session", self.save(rows))

    def test_count_and_order(self):
        rows = self.rows()
        self.refuse("fewer_calls_than_expected", self.save(rows), expected=4)
        self.assertEqual(
            self.refuse("more_calls_than_expected", self.log, expected=2)["position"], 3)
        self.refuse("calls_overlap_or_out_of_order", self.save([rows[0], rows[2], rows[1]]))
        rows[1]["standard_logging_object"]["endTime"] += 3600
        self.refuse("calls_overlap_or_out_of_order", self.save(rows))
        rows[1]["standard_logging_object"]["endTime"] = None
        self.refuse("invalid_times", self.save(rows))

    def test_import_reasons_are_passed_on_and_the_file_is_removed(self):
        rows = self.rows()
        report = self.refuse("unmatched_assistant_turn", self.save([rows[0], rows[2]]), expected=2)
        self.assertEqual(report["position"], 2)
        report, rest = self.cli(0, self.log, "--expected", 2, "--target", 2,
                                "--history", "transformed")
        self.assertEqual(report["history_status"], "unverified")
        self.assertIn("--history transformed", rest)
        self.out.unlink()
        for change, reason in (({"top_k": 5}, "unsupported_request"),
                               ({"temperature": 0.5}, "unsupported_decoding")):
            rows = self.rows()
            rows[2]["sent_body"]["extra_body"].update(change)
            self.refuse(reason, self.save(rows))

    def test_a_file_that_took_the_name_is_not_removed(self):
        def check(*args):
            self.log.with_name("mine").write_text("mine")
            os.replace(str(self.log.with_name("mine")), str(self.out))
            raise replay.InvalidReplay("unsupported_decoding")
        with patch.object(log_convert, "_replay_import", check):
            report, _ = self.cli(2, self.save(self.rows()), "--expected", 3, "--target", 2)
        self.assertEqual((report["reason"], self.out.read_text()), ("unsupported_decoding", "mine"))

    @staticmethod
    def callback():
        """The module litellm_logger. LiteLLM itself is not installed here."""
        base = types.ModuleType("litellm.integrations.custom_logger")
        base.CustomLogger = type("CustomLogger", (), {})
        names = {"litellm": types.ModuleType("litellm"), base.__name__: base,
                 "litellm.integrations": types.ModuleType("litellm.integrations")}
        with patch.dict(sys.modules, names), patch.object(sys, "path", [str(LOGS)] + sys.path):
            import litellm_logger
            return sys.modules.pop("litellm_logger")

    def test_calls_to_two_servers_or_providers(self):
        """The rows come from the callback itself, with the fields that LiteLLM gives it."""
        def log(*calls):
            if self.log.exists():
                self.log.unlink()
            out = self.callback().RequestLog(str(self.log))
            for row, (server, provider) in zip(self.rows(), calls):
                kwargs = {"litellm_call_id": "x", "additional_args": {"complete_input_dict": row["sent_body"]},
                          "original_response": row["answer"], "litellm_params": {"max_retries": 0},
                          "standard_logging_object": dict(row["standard_logging_object"], api_base=server,
                                                          custom_llm_provider=provider)}
                out.log_pre_api_call("m", [], kwargs)
                out.log_post_api_call(kwargs, None, None, None)
                out.log_success_event(kwargs, None, None, None)
            out.out.close()
            return self.log
        a, b = "http://127.0.0.1:8000/PRIVATE", "http://127.0.0.1:9000/PRIVATE"
        for calls, servers in (([(a, "openai")] * 3, "one"), ([("", "openai")] * 3, "not_recorded"),
                               ([(a, "openai"), ("", "openai"), (a, "openai")], "not_recorded")):
            report, _ = self.cli(0, log(*calls), "--expected", 3, "--target", 2)
            self.assertEqual((report["servers"], report["hidden_retries"]), (servers, "none_seen"))
            self.assertNotIn("PRIVATE", self.log.read_text(encoding="utf-8").replace("PRIVATE ", ""))
            self.out.unlink()
        for calls in ([(a, "openai"), (b, "openai"), (a, "openai")],
                      [(a, "openai"), (a, "hosted_vllm"), (a, "openai")],
                      [("", "openai"), ("", "hosted_vllm"), ("", "openai")]):
            report = self.refuse("mixed_servers", log(*calls))
            self.assertEqual(report["line"], 2)

    def test_a_cut_line_costs_only_that_call(self):
        rows, litellm_logger = self.rows(), self.callback()
        whole = "".join(json.dumps(row) + "\n" for row in rows)
        for before, after in (("", ""), (whole, whole), (whole + '{"sent_body": {"mod', whole + '{"sent_body": {"mod\n')):
            with self.subTest(before=before[-20:]):
                self.log.write_text(before, encoding="utf-8")
                litellm_logger.RequestLog(str(self.log)).out.close()
                self.assertEqual(self.log.read_text(encoding="utf-8"), after)
        with open(str(self.log), "a", encoding="utf-8") as log:
            log.write(json.dumps(self.rows("openai-tool")[0]) + "\n")
        self.assertEqual(self.refuse("invalid_data", self.log, "--session", "openai-plain")["line"], 4)
        kept = self.log.read_text(encoding="utf-8").splitlines(True)
        self.log.write_text("".join(kept[:3] + kept[4:]), encoding="utf-8")
        self.cli(0, self.log, "--session", "openai-plain", "--expected", 3, "--target", 2)

    def test_answer_of_another_call_is_refused(self):
        rows = self.rows()
        rows[2]["answer"] = self.rows("hosted_vllm-vllm-plain")[2]["answer"]
        report = self.refuse("answer_of_another_call", self.save([rows[0], self.rows("openai-tool")[0]]
                                                                 + rows[1:]), "--session", "openai-plain")
        self.assertEqual(report["line"], 4)
        self.assertNotIn("position", report)
        # A missing id is no mismatch here.
        for change in (lambda row: row["standard_logging_object"].update(id=None),
                       lambda row: row["standard_logging_object"].pop("id")):
            rows = self.rows()
            change(rows[2])
            self.cli(0, self.save(rows), "--expected", 3, "--target", 2)
            self.out.unlink()
        rows = self.rows()
        rows[2]["answer"] = json.dumps(dict(json.loads(rows[2]["answer"]), id=None))
        self.refuse("missing_response_id", self.save(rows))     # from the import check

    def test_same_reply_in_two_sessions_is_refused(self):
        rows, other = self.rows(), self.rows("hosted_vllm-vllm-plain")
        for name, session in (("openai-plain", rows), ("hosted_vllm-vllm-plain", other)):
            for turn in range(3):
                with self.subTest(session=name, turn=turn):
                    copy = json.loads(json.dumps(other))
                    copy[turn]["answer"] = rows[2]["answer"]
                    copy[turn]["standard_logging_object"]["id"] = rows[2]["standard_logging_object"]["id"]
                    report = self.refuse("reply_in_two_sessions", self.save(rows + copy), "--session", name)
                    self.assertEqual(report["line"], 3 if session is rows else 4 + turn)
        # The same values in another text are the same reply too.
        def rewritten(row, **changes):
            answer = json.loads(row["answer"])
            answer["choices"][0].pop("logprobs", None)
            answer["choices"][0]["message"]["reasoning_content"] = None
            return json.dumps(dict(answer, service_tier="x", **changes), separators=(",", ":"), sort_keys=True)
        for changes, code in (({}, 2), ({"created": 7}, 0), ({"id": "another"}, 0)):
            copy = json.loads(json.dumps(rows))
            for row in copy:
                row["answer"] = rewritten(row, **changes)
                row["standard_logging_object"]["trace_id"] = "b"
            report, _ = self.cli(code, self.save(rows + copy), "--session", "openai-plain",
                                 "--expected", 3, "--target", 2)
            self.assertEqual(report.get("reason"), "reply_in_two_sessions" if code else None)
            if not code:
                self.out.unlink()
        # Other sessions may have rows without an answer.
        for value in (None, {"id": 1}):
            broken = json.loads(json.dumps(other))
            broken[1]["answer"] = broken[2]["answer"] = value
            self.cli(0, self.save(rows + broken), "--session", "openai-plain", "--expected", 3, "--target", 2)
            self.out.unlink()

    def test_identity_of_a_reply_with_another_shape(self):
        shapes = [[], None, 1, ["x"], [[]], [["x"]], [{}], [{"message": ["x"]}], [{"message": {"tool_calls": 1}}],
                  [{"message": {"tool_calls": [["x"], [], 1, {"function": ["x"]}, {"function": {}}]}}]]
        found = [log_convert.reply_identity({"id": "a", "created": 1, "choices": shape}) for shape in shapes]
        self.assertEqual(len(set(found)), len(shapes))
        # Such a reply can be in a session that is not converted.
        rows, other = self.rows(), self.rows("openai-tool")
        other[1]["answer"] = json.dumps({"choices": [["x"]]})
        self.cli(0, self.save(rows + other), "--session", "openai-plain", "--expected", 3, "--target", 2)

    def test_both_providers_keep_the_id_of_the_reply(self):
        rows = [json.loads(line) for line in lines("litellm_calls.jsonl")]
        for provider in log_convert.PROVIDERS:
            mine = [r for r in rows if r["standard_logging_object"]["custom_llm_provider"] == provider]
            self.assertEqual(len(mine), 18)
            for row in mine:
                self.assertEqual(row["standard_logging_object"]["id"], json.loads(row["answer"])["id"])

    def test_thinking_text_that_was_not_sent_back(self):
        rows = self.rows("hosted_vllm-vllm-plain")
        rows[0]["answer"] = rows[0]["answer"].replace('"reasoning": null', '"reasoning": "Hm."')
        self.assertIn("Hm.", rows[0]["answer"])
        report = self.refuse("history_answer_changed", self.save(rows))
        self.assertEqual(report["position"], 2)
        self.cli(0, self.log, "--expected", 3, "--target", 2, "--history", "transformed")

    def test_extra_body_is_merged_the_way_the_client_does_it(self):
        rows = self.rows()
        for row in rows:
            row["sent_body"]["extra_body"] = {"seed": 9, "top_p": 1}
        self.cli(0, self.save(rows), "--expected", 3, "--target", 2)
        request = json.loads(self.out.read_text(encoding="utf-8").splitlines()[0])["request"]
        self.assertEqual(list(request), ["model", "messages", "temperature", "max_tokens",
                                         "seed", "top_p"])
        self.assertEqual(request["seed"], 9)
        self.out.unlink()
        rows[0]["sent_body"]["extra_body"] = "x"
        self.refuse("invalid_data", self.save(rows))

    def test_provider_and_hidden_retries(self):
        for change in ({"max_retries": None}, {"max_retries": 1}, {"attempts": None}):
            rows = self.rows()
            rows[1].update(change)
            report, _ = self.cli(0, self.save(rows), "--expected", 3, "--target", 2)
            self.assertEqual(report["hidden_retries"], "possible")
            self.out.unlink()
        rows[1]["standard_logging_object"]["custom_llm_provider"] = "anthropic"
        self.refuse("provider_not_tested", self.save(rows))

    def test_damaged_logs(self):
        text = self.save(self.rows()).read_text(encoding="utf-8")
        for broken, reason in (
                (text.replace('"temperature": 0', '"temperature": 1e-999', 1), "number_underflow"),
                (text.replace('"seed": 7', '"seed": 7.00000000000000000001', 1),
                 "request_number_precision_loss"),
                (text.replace('"seed": 7', '"seed": 7, "seed": 8', 1), "duplicate_field"),
                (text[:200], "invalid_data"), ("\n" + text, "invalid_data"),
                ("[]\n", "expected_json_object"), ("{}\n", "unrecognized_log_format")):
            with self.subTest(reason=reason):
                self.log.write_text(broken, encoding="utf-8")
                self.assertEqual(self.refuse(reason, self.log)["line"], 1)
        self.log.write_text("")
        self.refuse("session_not_found", self.log)
        self.refuse("expected_regular_file", self.root / "absent")
        with patch.object(log_convert, "LOG_BYTES", 10):
            self.refuse("log_too_large", LOGS / "litellm_calls.jsonl")

    def test_arguments(self):
        log = LOGS / "litellm_calls.jsonl"
        for extra, reason in (((), "invalid_arguments"),
                              (("--expected", 3, "--target", 4), "invalid_target_or_request_count"),
                              (("--expected", 3, "--target", 2, "--out", "x"), "duplicate_option")):
            self.assertEqual(self.cli(2, log, *extra)[0]["reason"], reason)


if __name__ == "__main__":
    unittest.main()
