"""Lossless compact replay plans, validated without real traces or model calls."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import replay


SECRET = "private-courier"
URL = "http://127.0.0.1:8090/v1"


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def history():
    source = Path(__file__).parent / "examples" / "session_replay" / "tool-plan.json"
    plan = json.loads(source.read_bytes())
    plan["target"] = 3
    requests, choices = plan["requests"], plan["baseline"]
    params = requests[0]["tools"][0]["function"]["parameters"]
    params["examples"] = [dict(z=0.01, a=[False, 2, None, "é"])]
    # The baseline message can have more fields than the exact replayed message.
    choices[0]["message"].update(refusal=None, annotations=[])
    requests[1]["messages"][-1]["content"] = SECRET
    for i in range(3, 7):
        messages = requests[-1]["messages"] + [
            choices[-1]["message"], dict(content=SECRET + str(i), role="user")]
        body = dict(requests[0], messages=messages, tool_choice="auto")
        if i == 4:  # New insertion order even when values compare equal.
            body["messages"] = body.pop("messages")
        if i == 5:
            body = deepcopy(body)
            example = body["tools"][0]["function"]["parameters"]["examples"][0]
            example["z"] = example.pop("z")
        requests.append(body)
        choices.append(dict(index=0, finish_reason="stop",
                            message=dict(role="assistant", content="status-%d" % i)))
    return plan


class CompactReplay(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.trace, self.plan = self.root / (SECRET + ".jsonl"), self.root / "plan.json"
        self.full = history()
        self.save()
        self.args = ["import", self.trace, "--expected", "6", "--target", "3"]
        self.compact = [*self.args, "--compact", "--out", self.plan]

    def save(self):
        with self.trace.open("wb") as out:
            for i, body in enumerate(self.full["requests"], 1):
                response = dict(id=SECRET + str(i), model=body["model"],
                                choices=[self.full["baseline"][i - 1]])
                row = dict(session_id=SECRET, position=i, request=body, response=response)
                out.write(encoded(row) + b"\n")

    def cli(self, code, *args):
        out, err = StringIO(), StringIO()
        with patch("socket.socket", side_effect=AssertionError("unexpected network")), \
             redirect_stdout(out), redirect_stderr(err):
            rc = replay.main(list(map(str, args)))
        self.assertEqual(err.getvalue(), "")
        for marker in (SECRET, str(self.root), "lookup", "call-1", "A12"):
            self.assertNotIn(marker, out.getvalue())
        result = json.loads(out.getvalue())
        self.assertEqual((rc, result["exit_code"]), (code, code), result)
        return result

    def test_reconstruction_matches_classic_import_and_private_digests(self):
        legacy = self.root / "v1"
        report = self.cli(0, *self.args, "--out", legacy)
        self.assertNotIn("plan_schema_version", report)
        report = self.cli(0, *self.args, "--compact")
        self.assertEqual((report["status"], report["plan_schema_version"]), ("valid_trace", 2))
        self.assertFalse(self.plan.exists())
        self.cli(0, *self.compact)
        if os.name == "posix":
            self.assertEqual(self.plan.stat().st_mode & 0o077, 0)
        content = self.plan.read_bytes()
        plan = json.loads(content)
        self.assertEqual(plan["expanded_sha256"], digest(self.full))
        self.assertEqual(plan["expanded_sha256"], hashlib.sha256(legacy.read_bytes()[:-1]).hexdigest())
        self.assertEqual([t["template"] for t in plan["requests"]], [0, 1, 2, 3, 4, 2])
        self.assertEqual([t["request_sha256"] for t in plan["requests"]],
                         [digest(x) for x in self.full["requests"]])
        self.assertEqual(encoded(list(replay._bodies(plan))), encoded(self.full["requests"]))
        self.assertEqual(encoded(plan["baseline"]), encoded(self.full["baseline"]))
        self.assertEqual(self.cli(0, "validate", self.plan)["history_status"], "append_only")
        self.cli(0, "validate", self.plan, "--history", "append-only")
        self.cli(2, *self.compact)
        self.assertEqual(self.plan.read_bytes(), content)

    def test_long_prefix_beyond_classic_trace_limit(self):
        # Over 16 MiB on disk, under 3 MiB when each repeated prefix is stored once.
        prefix = dict(role="system", content="x" * (2800 * 1024))
        for body in self.full["requests"]:
            body["messages"].insert(0, prefix)
        self.save()
        self.assertGreater(self.trace.stat().st_size, replay.TRACE_BYTES)
        self.assertEqual(self.cli(2, *self.args)["reason"], "trace_too_large")
        self.cli(0, *self.compact)
        self.assertLess(self.plan.stat().st_size, 3 * 1024 * 1024)
        self.cli(0, "validate", self.plan)
        for original, rebuilt in zip(self.full["requests"], replay._bodies(json.loads(self.plan.read_bytes()))):
            self.assertEqual(digest(original), digest(rebuilt))

    def test_import_limits_and_history_are_mandatory(self):
        for flag, reason in ((["--compact"], "duplicate_option"),
                             (["--history", "transformed"], "compact_requires_append_only")):
            self.assertEqual(self.cli(2, *self.compact, *flag)["reason"], reason)
        for setting, limit, reason in (
            ("COMPACT_ROW_BYTES", 64, "trace_record_too_large"),
            ("COMPACT_TRACE_BYTES", self.trace.stat().st_size - 1, "trace_too_large"),
            ("PLAN_BYTES", 50, "plan_too_large"),
            ("REPLY_BYTES", 30, "response_too_large"),
        ):
            with self.subTest(setting=setting), patch.object(replay, setting, limit):
                self.assertEqual(self.cli(2, *self.compact)["reason"], reason)
                self.assertFalse(self.plan.exists())
        self.full["requests"][-1]["messages"] = self.full["requests"][-1]["messages"][-1:]
        self.save()
        bad = self.cli(2, *self.compact)
        self.assertEqual((bad["reason"], bad["position"]), ("history_prefix_changed", 6))
        self.assertFalse(self.plan.exists())

    def test_full_plan_validated_before_any_contact_or_output(self):
        self.cli(0, *self.compact)
        plan = json.loads(self.plan.read_bytes())
        dest = self.root / "receipt"
        for path, value, reason in (
            (["target"], 4, "expanded_digest_mismatch"),
            (["baseline"], [], "incomplete_baseline"),
            (["baseline", -1, "message", "content"], "other", "expanded_digest_mismatch"),
            (["baseline", 0, "message", "tool_calls", 0, "id"], "other", "history_answer_changed"),
            (["requests", -1, "append", -1, "content"], "other", "request_digest_mismatch"),
            (["requests", -1, "template"], True, "invalid_compact_turn"),
            (["requests", -1, "template"], 999, "invalid_compact_turn"),
            (["requests", -1, "template"], 4, "request_digest_mismatch"),
            (["requests", 0, "append"], [], "invalid_compact_turn"),
            (["templates", 0, "messages"], [], "invalid_templates"),
            (["templates", 0, "temperature"], False, "request_digest_mismatch"),
            (["templates"], plan["templates"] + [plan["templates"][0]], "unused_template"),
            (["extra"], SECRET, "invalid_plan_schema"),
        ):
            with self.subTest(path=path):
                tampered = deepcopy(plan)
                obj = tampered
                for k in path[:-1]:
                    obj = obj[k]
                obj[path[-1]] = value
                self.plan.write_bytes(encoded(tampered))
                bad = self.cli(2, "run", self.plan, "--arm", "warm", "--base-url", URL, "--out", dest)
                self.assertEqual(bad["reason"], reason)
                self.assertFalse(dest.exists())
        self.plan.write_bytes(encoded(plan))
        for setting, reason in (("COMPACT_ROW_BYTES", "request_too_large"),
                                ("COMPACT_TRACE_BYTES", "expanded_requests_too_large")):
            with patch.object(replay, setting, 60):
                self.assertEqual(self.cli(2, "validate", self.plan)["reason"], reason)

    def test_inexact_decimal_rejected_before_digest_normalization(self):
        self.cli(0, *self.compact)
        for path, cli in ((self.trace, [*self.args, "--compact"]), (self.plan, ["validate", self.plan])):
            raw = path.read_bytes()
            path.write_bytes(raw.replace(b'"z":0.01', b'"z":0.0100000000000000001'))
            self.assertEqual(self.cli(2, *cli)["reason"], "request_number_precision_loss")

    def record(self, arm, run, *, drift=False, difference=False, metadata=None):
        path = self.root / str(run)
        start = 1 if arm == "warm" else self.full["target"]
        sequence = iter(range(start, 7))

        def reply(endpoint, body):
            pos = next(sequence)
            self.assertEqual(encoded(body), encoded(self.full["requests"][pos - 1]))
            choice = deepcopy(self.full["baseline"][pos - 1])
            if pos == 1:
                choice["message"]["tool_calls"][0]["id"] = "regenerated"
            if (drift and pos == 2) or (difference and arm == "cold" and pos == 6):
                choice["message"]["content"] = "changed"
            usage = dict(prompt_tokens=pos * 24, completion_tokens=3,
                         prompt_tokens_details=dict(cached_tokens=0 if pos == start else 12))
            return dict(id="live-%s-%s" % (run, pos), model=body["model"],
                        choices=[choice], usage=usage, **(metadata or {}))

        with patch.object(replay, "_post", side_effect=reply):
            result = self.cli(2 if metadata else 0, "run", self.plan, "--base-url", URL,
                              "--out", path, "--arm", arm)
        if metadata:
            self.assertEqual(path.stat().st_size, 0)
            return result["reason"]
        self.assertIsNone(next(sequence, None))
        self.assertNotIn(SECRET, path.read_text())
        receipt = json.loads(path.read_bytes())
        self.assertEqual(receipt["plan_sha256"], digest(json.loads(self.plan.read_bytes())))
        self.assertEqual([r["request_sha256"] for r in receipt["observations"]],
                         [digest(b) for b in self.full["requests"][start - 1:]])
        return path

    def test_replay_agreement_difference_control_drift_and_plan_binding(self):
        self.cli(0, *self.compact)
        arms = ("warm", "cold", "cold", "warm")
        for trial, code in enumerate((0, 1, 2)):
            files = [self.record(arm, 4 * trial + i, drift=trial == 2, difference=trial >= 1)
                     for i, arm in enumerate(arms)]
            result = self.cli(code, "compare", self.plan, *files)
            self.assertEqual(result["status"], ("agreement", "difference", "inconclusive")[trial])
            if trial == 1:
                self.assertEqual(result["first_difference"], 6)
            if trial == 2:
                self.assertEqual(result["first_control_difference"], 2)
        legacy = self.root / "legacy"
        self.cli(0, *self.args, "--out", legacy)
        self.assertEqual(self.cli(2, "compare", legacy, *files)["reason"], "plan_changed")

    def test_live_retries_and_error_status_cannot_supply_observations(self):
        self.cli(0, *self.compact)
        for key, value, reason in (
            ("retried", True, "retry_or_invalid_attempt"),
            ("attempt", 2, "retry_or_invalid_attempt"),
            ("num_retries", False, "retry_or_invalid_attempt"),
            ("http_status", 429, "invalid_http_status"),
            ("status_code", 500, "invalid_http_status"),
        ):
            with self.subTest(key=key):
                self.assertEqual(self.record("warm", key, metadata={key: value}), reason)


if __name__ == "__main__":
    unittest.main()
