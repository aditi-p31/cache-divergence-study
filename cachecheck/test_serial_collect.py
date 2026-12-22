"""From a private job to a decision. No endpoint, credentials or checkout scripts."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import doctor
import replay
import serial_collect
import serial_trial as trial
import stability as st
import study


LOCAL = "http://127.0.0.1:8765/v1"
PRIVATE = "synthetic-private"


class InstalledWorkflow(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix=PRIVATE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        sock = patch("socket.socket", side_effect=AssertionError("offline"))
        sock.start()
        self.addCleanup(sock.stop)
        post = patch.object(replay, "_post", side_effect=AssertionError("unexpected send"))
        self.post = post.start()
        self.addCleanup(post.stop)

    def cli(self, code, *args, main=trial.main):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            result = main(list(map(str, args)))
        self.assertEqual(err.getvalue(), "")
        self.assertNotIn(PRIVATE, out.getvalue())
        self.assertEqual(result, code, out.getvalue())
        report = json.loads(out.getvalue())
        self.assertEqual(report["exit_code"], code)
        return report

    def setup_job(self, name="prices", run="one"):
        self.folder = self.root / run
        report = self.cli(0, "init", self.folder, "--example", name, "--passes", 3)
        self.assertEqual(report["requests_per_session"], 6)
        self.job = self.folder / "job.json"
        self.key = self.folder / "answers.json"
        self.plan = self.folder / "plan.json"
        job = json.loads(self.job.read_bytes())
        self.answers = json.loads(self.key.read_bytes())
        self.assertEqual(set(self.answers), set(job["order"]))
        job["settings"]["server_build"] = PRIVATE
        self.job.write_text(json.dumps(job), encoding="utf-8")
        self.pin = self.cli(0, "prepare", self.job, self.plan)["plan_sha256"]
        self.assertEqual(self.pin, sha256(self.plan.read_bytes()).hexdigest())
        self.assertNotIn(PRIVATE, self.plan.read_text(encoding="utf-8"))
        self.assertEqual(json.loads(self.plan.read_bytes())["schema_version"], 2)
        self.cli(0, "validate", self.plan, "--plan-sha256", self.pin)

    def collect(self, arm, *, wrong=False):
        dest = self.folder / (arm + ".jsonl")
        job = json.loads(self.job.read_bytes())
        keys = iter(job["order"] * job["passes"])

        def reply(endpoint, body):
            self.assertEqual(endpoint, ("127.0.0.1", 8765))
            key = next(keys)
            self.assertEqual(body, job["requests"][key])
            value = self.answers[key] if not wrong else "C"
            text = value if type(value) is str else json.dumps(value)
            cached = 75 if arm == "on" and self.post.call_count % 6 not in (1, 2) else 0
            return dict(id=PRIVATE + str(self.post.call_count), system_fingerprint=PRIVATE,
                        model=body["model"], choices=[dict(finish_reason="stop",
                        message=dict(role="assistant", content=text))],
                        usage=dict(prompt_tokens=100, completion_tokens=8,
                                   prompt_tokens_details=dict(cached_tokens=cached)))

        self.post.side_effect = reply
        report = self.cli(0, "collect", self.job, self.plan, arm, LOCAL, dest,
                          "--plan-sha256", self.pin)
        self.assertEqual(report["observations"], 6)
        self.assertNotIn(PRIVATE, dest.read_text(encoding="utf-8"))
        rows = list(map(json.loads, dest.read_bytes().splitlines()))
        self.assertEqual({r["plan_sha256"] for r in rows}, {self.pin})
        self.assertEqual(len({r["session_id"] for r in rows}), 1)
        return dest

    def test_each_job_can_be_collected_and_scored(self):
        for name in ("routing", "search", "prices"):
            with self.subTest(name=name):
                self.setup_job(name, name)
                on, off = self.collect("on"), self.collect("off")
                self.assertEqual(self.cli(0, "check", self.plan, on, off)["status"], "stable")
                if os.name == "posix":
                    for path in (self.folder, self.job, self.plan, self.key, on, off):
                        self.assertFalse(path.stat().st_mode & 0o077)
                args = ["check", self.plan, on, off, "--plan-sha256", self.pin, "--answers", self.key,
                        "--answers-sha256", sha256(self.key.read_bytes()).hexdigest()]
                res = self.cli(0, *args, "--min-reuse-percent", 75, main=study.main)
                self.assertEqual(res["quality"], "correct")
                self.assertTrue(res["plans_pinned"])
                self.cli(2, *args, "--min-reuse-percent", 76, main=study.main)

    def test_stable_misrouting_is_a_failed_quality_check(self):
        self.setup_job("routing")
        on, off = self.collect("on", wrong=True), self.collect("off", wrong=True)
        self.cli(0, "check", self.plan, on, off)
        r = self.cli(1, "check", self.plan, on, off, "--answers", self.key,
                     "--answers-sha256", sha256(self.key.read_bytes()).hexdigest(), main=study.main)
        self.assertEqual(r["status"], "incorrect")
        self.assertEqual(r["sites"]["left"]["metrics"]["label"]["quality"]["neither_correct"], 6)

    def test_key_is_validated_before_collection_and_cannot_be_replaced_afterward(self):
        self.setup_job("routing")
        self.plan = self.folder / "bound.json"
        self.key.write_bytes(b'{"a1":"A"}')
        self.cli(2, "prepare", self.job, self.plan, "--answers", self.key)
        self.assertFalse(self.plan.exists())
        self.key.write_bytes(replay._encode(self.answers))
        report = self.cli(0, "prepare", self.job, self.plan, "--answers", self.key)
        self.assertEqual(report["answers_sha256"], sha256(self.key.read_bytes()).hexdigest())
        self.pin = report["plan_sha256"]
        on, off = self.collect("on"), self.collect("off")
        self.cli(0, "check", self.plan, on, off)
        args = ["check", self.plan, on, off, "--plan-sha256", self.pin]
        self.assertIn("frozen_answers_required", self.cli(2, *args, main=study.main)["reasons"])
        args += ["--answers", self.key, "--answers-sha256"]
        self.cli(0, *args, report["answers_sha256"], main=study.main)
        self.key.write_bytes(replay._encode(dict(self.answers, a1="C")))
        changed = self.cli(2, *args, sha256(self.key.read_bytes()).hexdigest(), main=study.main)
        self.assertIn("frozen_answers_changed", changed["reasons"])

    def test_prevent_relabel_and_run_mix_without_separately_saved_digest(self):
        self.setup_job()
        on, off = self.collect("on"), self.collect("off")
        other = self.folder / "other.json"
        pin = self.cli(0, "prepare", self.job, other)["plan_sha256"]
        self.assertNotEqual(pin, self.pin)
        self.cli(2, "check", other, on, off, "--plan-sha256", pin)
        plan = json.loads(self.plan.read_bytes())
        pair = plan["pairs"][0]
        pair["control"], pair["affected"] = pair["affected"], pair["control"]
        self.plan.write_text(json.dumps(plan), encoding="utf-8")
        self.assertIn("plan_digest_mismatch", self.cli(2, "check", self.plan, on, off)["reasons"])

    def test_mixed_and_reused_sessions(self):
        self.setup_job()
        on, off = self.collect("on"), self.collect("off")
        rows = list(map(json.loads, on.read_bytes().splitlines()))
        session = json.loads(off.read_bytes().splitlines()[0])["session_id"]
        for row in reversed(rows):
            row["session_id"] = session
            on.write_bytes(b"".join(replay._encode(r) + b"\n" for r in rows))
            issue = "reused_session" if row is rows[0] else "mixed_sessions"
            self.assertIn(issue, self.cli(2, "check", self.plan, on, off)["reasons"])

    def test_input_errors_precede_requests_and_output(self):
        self.setup_job()
        dest = self.folder / "rows.jsonl"
        args = ["collect", self.job, self.plan, "on", LOCAL, dest]
        self.cli(2, *args, "--plan-sha256", "f" * 64)
        self.cli(2, *args, "--plan-sha256", self.pin, "--plan-sha256", self.pin)
        self.plan.write_bytes(self.plan.read_bytes() + b"\n")
        self.cli(2, *args, "--plan-sha256", self.pin)
        job = json.loads(self.job.read_bytes())
        job["requests"]["a1"]["messages"][0]["content"] += PRIVATE
        self.job.write_text(json.dumps(job), encoding="utf-8")
        self.cli(2, *args)
        self.assertFalse(dest.exists())
        self.post.assert_not_called()

    def test_renaming_and_reordering_does_not_create_a_control(self):
        self.setup_job()
        job = json.loads(self.job.read_bytes())
        job["requests"]["c1"] = dict(reversed(list(job["requests"]["a1"].items())))
        self.job.write_text(json.dumps(job), encoding="utf-8")
        report = self.cli(2, "prepare", self.job, self.folder / "other.json")
        self.assertIn("duplicate_request", report["reasons"])
        self.post.assert_not_called()

    def test_same_chat_with_other_options_cannot_serve_as_a_control(self):
        self.setup_job("routing")
        job = json.loads(self.job.read_bytes())
        source = job["requests"]["a1"]
        for override in (dict(temperature=0.0), dict(stream=False), dict(n=1), dict(stop=None),
                         dict(top_p=1.0), dict(seed=42), dict(max_tokens=128),
                         dict(response_format={"type": "text"})):
            with self.subTest(override=override):
                job["requests"]["c1"] = dict(source, **override)
                self.job.write_bytes(replay._encode(job))
                dest = self.folder / "other.json"
                report = self.cli(2, "prepare", self.job, dest, "--answers", self.key)
                self.assertIn("duplicate_request", report["reasons"])
                self.assertFalse(dest.exists())
        self.post.assert_not_called()

    def test_assistant_defaults_cannot_create_a_control(self):
        self.setup_job("routing")
        job = json.loads(self.job.read_bytes())
        first, second = job["requests"].values()
        start = dict(role="user", content=PRIVATE)
        reply = dict(role="assistant", content="OK")
        end = dict(role="user", content="And now?")
        for left, right in (({}, {"refusal": None}), ({}, {"annotations": []}),
                            ({}, {"tool_calls": []}), ({}, {"tool_calls": None}),
                            ({}, {"reasoning": "", "audio": None, "function_call": None}),
                            ({"reasoning": "thought"}, {"reasoning_content": "thought"})):
            with self.subTest(left=left, right=right):
                first["messages"] = [start, dict(reply, **left), end]
                second["messages"] = [start, dict(reply, **right), end]
                self.job.write_bytes(replay._encode(job))
                dest = self.folder / "other.json"
                self.assertIn("duplicate_request", self.cli(2, "prepare", self.job, dest)["reasons"])
                self.assertFalse(dest.exists())
                legacy, _ = serial_collect.prepare(job)
                self.plan.write_bytes(replay._encode(dict(legacy, schema_version=2, trial_id="d" * 64)))
                checked = self.cli(2, "validate", self.plan, "--job", self.job)
                self.assertIn("duplicate_request", checked["reasons"])
        self.post.assert_not_called()

    def test_tool_ids_are_local_but_result_bindings_matter(self):
        self.setup_job("routing")
        job = json.loads(self.job.read_bytes())
        first, second = job["requests"].values()

        def messages(ids):
            calls = [dict(type="function", id=key, function=dict(name="lookup", arguments=arg))
                     for key, arg in zip(ids, ('{"a":1}', '{"a":2}'))]
            return [dict(role="user", content=PRIVATE), dict(role="assistant", tool_calls=calls),
                    dict(role="tool", tool_call_id=ids[0], content="x"),
                    dict(role="tool", tool_call_id=ids[1], content="y")]

        first["messages"] = messages(("a", "b"))
        other = second["messages"] = messages(("c", "d"))
        other[1]["content"] = None
        other[2]["name"] = "lookup"
        self.job.write_bytes(replay._encode(job))
        dest = self.folder / "other.json"
        self.assertIn("duplicate_request", self.cli(2, "prepare", self.job, dest)["reasons"])
        self.assertFalse(dest.exists())
        # Exchanging which call got each result must keep the histories distinct.
        other[2]["tool_call_id"], other[3]["tool_call_id"] = "d", "c"
        self.job.write_bytes(replay._encode(job))
        self.plan = dest
        self.pin = self.cli(0, "prepare", self.job, dest)["plan_sha256"]
        self.collect("on")
        self.assertEqual([replay._encode(c[0][1]) for c in self.post.call_args_list],
                         [replay._encode(first), replay._encode(second)] * 3)

    def test_old_plan_with_distinct_wire_digests_but_identical_chat(self):
        self.setup_job("routing")
        job = json.loads(self.job.read_bytes())
        source = job["requests"]["a1"]
        copy = dict(source, temperature=0.0,
                    messages=[dict(reversed(list(source["messages"][0].items())))])
        self.assertNotEqual(trial.digest(source), trial.digest(copy))
        job["requests"]["c1"] = copy
        self.job.write_bytes(replay._encode(job))
        # The legacy workflow still accepts these two distinct wire bodies.
        legacy, _ = serial_collect.prepare(job)
        plan = dict(legacy, schema_version=2, trial_id="d" * 64)
        self.plan.write_bytes(replay._encode(plan) + b"\n")
        pin = sha256(self.plan.read_bytes()).hexdigest()
        self.cli(0, "validate", self.plan, "--plan-sha256", pin)
        dest = self.folder / "on.jsonl"
        for args in (("validate", self.plan, "--job", self.job),
                     ("collect", self.job, self.plan, "on", LOCAL, dest)):
            report = self.cli(2, *args, "--plan-sha256", pin)
            self.assertIn("duplicate_request", report["reasons"])
        self.assertFalse(dest.exists())
        self.post.assert_not_called()

    def test_distinct_chat_order_and_original_wire_hash_are_preserved(self):
        self.setup_job("routing")
        job = json.loads(self.job.read_bytes())
        first, second = job["requests"].values()
        messages = first["messages"] + second["messages"]
        first.update(messages=messages, temperature=0.0)
        second.update(messages=messages[::-1], stream=False)
        self.job.write_bytes(replay._encode(job))
        self.plan = self.folder / "other.json"
        self.pin = self.cli(0, "prepare", self.job, self.plan)["plan_sha256"]
        rows = list(st._rows(self.collect("on")))
        self.assertEqual([r["request_sha256"] for r in rows],
                         [trial.digest(first), trial.digest(second)] * 3)
        self.assertEqual([replay._encode(c[0][1]) for c in self.post.call_args_list],
                         [replay._encode(first), replay._encode(second)] * 3)

    def test_bound_python_plan_is_independent_and_rechecked_before_sending(self):
        for edit in ("order", "choices", "control", "domains"):
            with self.subTest(edit=edit):
                job, _ = serial_collect._example("routing", 3)
                plan, domains = serial_collect.prepare(job, trial_id="1" * 64)
                before = trial._plan_digest(plan)
                if edit == "order":
                    job["order"].reverse()
                elif edit == "choices":
                    job["pairs"][0]["affected"]["labels"].reverse()
                elif edit == "control":
                    job["requests"]["c1"] = dict(job["requests"]["a1"], n=1)
                else:
                    domains.pop("c1")
                self.assertEqual(trial._plan_digest(plan), before)
                with self.assertRaises(st.InvalidInput):
                    serial_collect.collect(job, plan, domains, "on", None, BytesIO())
                self.post.assert_not_called()

    def test_incomplete_reply_blocks_collection(self):
        self.setup_job()
        self.post.side_effect = None
        self.post.return_value = dict(id=PRIVATE, model="local-model",
            choices=[dict(finish_reason="stop", message=dict(role="assistant", content="A"))],
            usage=dict(prompt_tokens=100, completion_tokens=2))
        dest = self.folder / "rows.jsonl"
        self.cli(2, "collect", self.job, self.plan, "on", LOCAL, dest)
        self.assertEqual(self.post.call_count, 1)
        self.assertEqual(dest.read_bytes(), b"")

    def test_custom_runner_can_bind_each_session_once(self):
        self.setup_job("routing")
        job = json.loads(self.job.read_bytes())
        plan = json.loads(self.plan.read_bytes())
        with self.assertRaises(st.InvalidInput):
            trial.start_session(self.plan, plan_sha256="0" * 64)
        logs = []
        for arm in ("on", "off"):
            fields = trial.start_session(self.plan, plan_sha256=self.pin)
            rows = []
            for n in range(1, 4):
                for k in plan["order"]:
                    answer = self.answers[k]
                    reply = dict(id=str([n, k, arm]), model="local-model",
                                 choices=[dict(finish_reason="stop", message=dict(role="assistant", content=answer))],
                                 usage=dict(prompt_tokens=100, completion_tokens=2,
                                            prompt_tokens_details=dict(cached_tokens=80 if arm == "on" and n > 1 else 0)))
                    rows.append(trial.from_chat(probe_id=k, pass_number=n, condition=arm,
                                settings=job["settings"], request=job["requests"][k], response=reply,
                                outcome={"label": answer}, **fields))
            logs.append(rows)
        self.assertEqual(trial.analyze(plan, *logs)["status"], "stable")

    @unittest.skipUnless(os.name == "posix", "derived capture files require POSIX")
    def test_independent_telemetry_through_custom_runner_to_scored_study(self):
        self.setup_job("routing")
        job = json.loads(self.job.read_bytes())
        plan = json.loads(self.plan.read_bytes())
        captures, events, schedule = [], [], []
        sessions = {}
        for arm in ("on", "off"):
            sessions[arm] = trial.start_session(self.plan, plan_sha256=self.pin)
            for n in range(1, plan["passes"] + 1):
                for k in plan["order"]:
                    schedule.append((n, k))
                    request = job["requests"][k]
                    scope = dict(run_id=PRIVATE, engine_id=PRIVATE + arm, condition=arm,
                                 ordinal=len(schedule))
                    rid = PRIVATE + str(len(schedule))
                    answer = dict(role="assistant", content=self.answers[k])
                    response = dict(id=rid, model=request["model"], usage=dict(prompt_tokens=80,
                                    completion_tokens=2), choices=[dict(message=answer, finish_reason="stop")])
                    captures.append(dict(scope, request=request, response=response))
                    events.append(dict(scope, response_id=rid, request_sha256=trial.digest(request),
                                       model=request["model"], prompt_tokens=80,
                                       cached_tokens=60 if arm == "on" and n > 1 else 0))
        left, right, dest = [self.folder / k for k in ("raw", "events", "derived")]
        for path, rows in ((left, captures), (right, reversed(events))):
            path.write_bytes(b"".join(replay._encode(r) + b"\n" for r in rows))
        original = left.read_bytes()
        result = self.cli(0, "join", left, right, "--expected", 12, "--out", dest, main=doctor.main)
        self.assertEqual(result["engine_only"], 12)
        self.assertEqual(left.read_bytes(), original)
        logs = {"on": [], "off": []}
        for item, (n, k) in zip(map(json.loads, dest.read_bytes().splitlines()), schedule):
            self.assertEqual(item["count_source"], "engine_only")
            arm = item["condition"]
            answer = item["response"]["choices"][0]["message"]["content"]
            logs[arm].append(trial.from_chat(probe_id=k, pass_number=n, condition=arm,
                settings=job["settings"], request=item["request"], response=item["response"],
                outcome={"label": answer}, **sessions[arm]))
        study_report = study.analyze(plan, logs["on"], logs["off"], answers=self.answers,
                                     min_reuse_percent=75)
        self.assertEqual(study_report["quality"], "correct")
        self.assertEqual(study_report["exit_code"], 0)

    def test_init_protects_existing_paths_and_rejects_ambiguous_options(self):
        path = self.root / "new"
        for args in (("--passes", "0"), ("--passes", "129"), ("--passes", "5", "--passes", "2"),
                     ("--example", "routing", "--example", "prices"), ("--unknown", PRIVATE)):
            self.cli(2, "init", path, *args)
            self.assertFalse(path.exists())
        self.assertEqual(self.cli(0, "init", path)["passes"], 5)
        self.cli(2, "init", path)
        self.post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
