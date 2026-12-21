"""Offline collector checks against the installed wheel. Run with python -IB test_collect.py."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from llm_cachecheck import replay, serial_trial


HERE = Path(__file__).resolve().parent
SPEC = spec_from_file_location("serial_collector", HERE / "collect.py")
collector = module_from_spec(SPEC)
SPEC.loader.exec_module(collector)
PRIVATE = "synthetic-private"
LOCAL = "http://127.0.0.1:32123/v1"


class Collector(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(prefix=PRIVATE)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "job.json"
        self.plan = self.root / "plan.json"
        self.job = json.loads((HERE / "job.json").read_bytes())
        self.job["settings"].update(server_build=PRIVATE, model_revision=PRIVATE)
        for body in self.job["requests"].values():
            body["model"] = PRIVATE
            body["messages"][0]["content"] += " " + PRIVATE
        self.write(self.job)
        sockets = patch("socket.socket", side_effect=AssertionError("unexpected network"))
        sockets.start()
        self.addCleanup(sockets.stop)
        api = patch.object(replay, "_post", side_effect=AssertionError("unexpected request"))
        self.post = api.start()
        self.addCleanup(api.stop)

    def write(self, job):
        self.path.write_text(json.dumps(job), encoding="utf-8")

    def cli(self, expected, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = collector.main(list(map(str, args)))
        self.assertEqual(err.getvalue(), "")
        self.assertNotIn(PRIVATE, out.getvalue())
        self.assertEqual(code, expected, out.getvalue())
        result = json.loads(out.getvalue())
        self.assertEqual(result["exit_code"], expected)
        return result

    def check_private(self, path):
        if os.name == "posix":
            self.assertEqual(path.stat().st_mode & 0o077, 0)
        self.assertNotIn(PRIVATE, path.read_text(encoding="utf-8"))

    def prepare(self):
        report = self.cli(0, "prepare", self.path, self.plan)
        self.assertEqual(report["status"], "prepared")
        self.post.assert_not_called()
        self.check_private(self.plan)
        return json.loads(self.plan.read_bytes())

    def session(self, arm, *, bad_rank=False):
        output = self.root / (arm + ".jsonl")
        sent = []

        def post(endpoint, body):
            self.assertEqual(endpoint, ("127.0.0.1", 32123))
            order = self.job["order"]
            i = len(sent)
            number = i // len(order) + 1
            key = order[i % len(order)]
            self.assertEqual(body, self.job["requests"][key])
            sent.append((number, key))
            answer = '["B","C","A"]' if key == "a1" else '["B","A","C"]'
            if key == "a1" and arm == "on" and number == 1:
                answer = '["A","B","C"]'
            if i == 1 and bad_rank:
                answer = '["A","A","B"]'
            usage = dict(prompt_tokens=40, completion_tokens=8,
                         prompt_tokens_details=dict(cached_tokens=32 if arm == "on" and number > 1 else 0))
            choice = dict(finish_reason="stop", message=dict(role="assistant", content=answer))
            return dict(id=PRIVATE + arm + str(i), system_fingerprint=PRIVATE, model=body["model"],
                        choices=[choice], usage=usage)

        self.post.side_effect = post
        report = self.cli(2 if bad_rank else 0, "collect", self.path, self.plan, arm, LOCAL, output)
        self.check_private(output)
        rows = list(map(json.loads, output.read_bytes().splitlines()))
        self.assertEqual(report["observations"], self.job["passes"] * len(self.job["order"]))
        self.assertEqual(report["invalid"], int(bad_rank))
        self.assertEqual(len(rows), report["observations"])
        self.assertEqual([(r["pass"], r["id"]) for r in rows], sent)
        self.assertTrue(all(r["condition"] == arm for r in rows))
        return rows

    def test_prepared_plan_and_complete_matched_sessions(self):
        plan = self.prepare()
        self.assertEqual(plan["settings_sha256"], serial_trial.digest(self.job["settings"]))
        self.assertEqual(plan["order"], self.job["order"])
        for probe in plan["pairs"][0].values():
            self.assertEqual(probe["request_sha256"], serial_trial.digest(self.job["requests"][probe["id"]]))
        report = serial_trial.analyze(plan, self.session("on"), self.session("off"))
        self.assertEqual(report["status"], "changed")
        self.assertEqual(report["matched_on_first_only_off_stable"]["affected_only"], 1)
        self.assertNotIn(PRIVATE, json.dumps(report))

    def test_invalid_model_ranking_is_recorded_and_blocks_comparison(self):
        plan = self.prepare()
        rows = self.session("on", bad_rank=True)
        self.assertIs(rows[1]["invalid"], True)
        self.assertNotIn("ranking", rows[1])
        report = serial_trial.analyze(plan, rows, self.session("off"))
        self.assertEqual(report["exit_code"], 2)
        self.assertIn("invalid_outcome", report["reasons"])

    def test_exact_labels_and_full_rankings_only(self):
        labels = ("label", {"keep": 0, "skip": 1})
        self.assertEqual(collector.parse(" keep\n", labels), {"label": "keep"})
        self.assertEqual(collector.parse("Keep", labels), {"invalid": True})
        ranks = ("ranking", {"A": 0, "B": 1})
        for text in ("A B", '["A"]', '["A","C"]', '["A","A"]', '[["A"],"B"]', '{"A":1}', "null"):
            with self.subTest(text=text):
                self.assertEqual(collector.parse(text, ranks), {"invalid": True})

    def test_changed_settings_request_order_and_passes_block_collection(self):
        self.prepare()
        output = self.root / "rows.jsonl"
        changed = deepcopy(self.job)
        changed["requests"]["a1"]["messages"][0]["content"] += "?"
        for job in (changed, dict(self.job, settings={"model_revision": "other"}),
                    dict(self.job, order=self.job["order"][::-1]), dict(self.job, passes=3)):
            self.write(job)
            report = self.cli(2, "collect", self.path, self.plan, "on", LOCAL, output)
            self.assertIn("plan_changed", report["reasons"])
            self.assertFalse(output.exists())
        self.post.assert_not_called()

    def test_reject_unplanned_bodies_and_cache_override(self):
        for key, value in (("cache_prompt", True), ("temperature", 1), ("tools", []), ("model", "other")):
            job = deepcopy(self.job)
            job["requests"]["a1"][key] = value
            self.write(job)
            self.cli(2, "prepare", self.path, self.plan)
        job = deepcopy(self.job)
        job["requests"]["extra"] = job["requests"]["a1"]
        self.write(job)
        self.cli(2, "prepare", self.path, self.plan)
        self.assertFalse(self.plan.exists())
        self.post.assert_not_called()

    def test_thinking_switch_is_strict_and_part_of_plan(self):
        job = deepcopy(self.job)
        body = job["requests"]["a1"]
        for options in ({"enable_thinking": 0}, {"enable_thinking": True, "other": True}):
            body["chat_template_kwargs"] = options
            self.write(job)
            self.cli(2, "prepare", self.path, self.plan)
        body["chat_template_kwargs"] = {"enable_thinking": False}
        self.write(job)
        self.prepare()
        body["chat_template_kwargs"]["enable_thinking"] = True
        self.write(job)
        report = self.cli(2, "collect", self.path, self.plan, "on", LOCAL, self.root / "rows")
        self.assertIn("plan_changed", report["reasons"])
        self.post.assert_not_called()

    def test_unknown_cache_count_never_becomes_a_zero(self):
        self.prepare()
        self.post.side_effect = None
        choice = dict(finish_reason="stop", message=dict(role="assistant", content='["A","B","C"]'))
        self.post.return_value = dict(id=PRIVATE, model=PRIVATE, choices=[choice],
                                      usage=dict(prompt_tokens=40, completion_tokens=8))
        output = self.root / "rows.jsonl"
        self.cli(2, "collect", self.path, self.plan, "off", LOCAL, output)
        self.assertEqual(self.post.call_count, 1)
        if output.exists():
            self.assertEqual(output.read_bytes(), b"")

    def test_local_only_and_no_overwrite(self):
        self.prepare()
        output = self.root / "rows.jsonl"
        for url in ("http://example.invalid:80", "http://127.0.0.1:32123/v1?key=" + PRIVATE,
                    "http://" + PRIVATE + "@127.0.0.1:32123"):
            self.cli(2, "collect", self.path, self.plan, "on", url, output)
            self.assertFalse(output.exists())
        frozen = self.plan.read_bytes()
        self.cli(2, "prepare", self.path, self.plan)
        self.assertEqual(self.plan.read_bytes(), frozen)
        output.write_bytes(b"existing")
        self.cli(2, "collect", self.path, self.plan, "on", LOCAL, output)
        self.assertEqual(output.read_bytes(), b"existing")
        self.post.assert_not_called()

    def test_transport_failures_are_private(self):
        self.prepare()
        self.post.side_effect = OSError(PRIVATE)
        output = self.root / "rows.jsonl"
        self.cli(2, "collect", self.path, self.plan, "off", LOCAL, output)
        self.assertEqual(self.post.call_count, 1)
        if output.exists():
            self.assertEqual(output.read_bytes(), b"")


if __name__ == "__main__":
    unittest.main()
