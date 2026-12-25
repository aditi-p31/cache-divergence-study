"""Check an unprimed serial trial, including missing telemetry and ordering errors."""
import contextlib
from copy import deepcopy
import io
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import serial_collect
import serial_trial as trial
import stability as st


def request(identity):
    return dict(model="private-model", temperature=0, max_tokens=32,
                messages=[dict(role="user", content="private-question-" + identity)])


def response(identity, cached):
    return dict(id=identity, model="private-model", system_fingerprint="private-build",
                choices=[dict(message=dict(role="assistant", content="private-answer"),
                              index=0, finish_reason="stop")],
                usage=dict(prompt_tokens=200, completion_tokens=7, total_tokens=207,
                           prompt_tokens_details=dict(cached_tokens=cached)))


def workload(passes=4):
    keys = ("private-x", "private-y")
    settings = dict(build="private-build")
    pair = {g: dict(id=k, candidates=["A", "B"], request_sha256=trial.digest(request(k)))
            for g, k in zip(("affected", "control"), keys)}
    plan = dict(schema_version=1, settings_sha256=trial.digest(settings), passes=passes,
                order=list(keys), pairs=[pair])
    logs = {}
    for arm in ("on", "off"):
        rows = logs[arm] = []
        for i in range(1, passes + 1):
            for k in keys:
                hit = arm == "on" and i > 1
                rows.append(trial.from_chat(
                    probe_id=k, pass_number=i, condition=arm, settings=settings, request=request(k),
                    response=response(arm + k + str(i), 140 if hit else 0),
                    outcome={"ranking": list("BA" if hit and k == keys[0] else "AB")}))
    return plan, logs["on"], logs["off"]


class SerialTrial(unittest.TestCase):
    def test_recorded_order_sensitivity(self):
        result = trial._demo()
        self.assertEqual((result["exit_code"], result["requests"]), (0, 64))
        orders = result["per_session_pair"]
        for i, name in enumerate(("affected_first", "control_first")):
            self.assertEqual(orders[name]["affected_first_on_cached_tokens"], 55 * i)
            self.assertEqual(orders[name]["affected_on_off"]["disagreements"], 3 + i)
            self.assertEqual(orders[name]["affected_off_changes"], 0)
        self.assertIn("accuracy_not_scored", result["warnings"])

    def test_preflight_checks_identity_exposure_and_errors(self):
        q = request("one")
        q["chat_template_kwargs"] = {"enable_thinking": False}
        replies = [response(str(i), cached) for i, cached in enumerate((0, 140, 0))]
        self.assertEqual(trial.preflight(q, *replies)["cached_tokens"], [0, 140, 0])
        for i, changes in ((1, {"id": "0"}), (2, {"system_fingerprint": "other"}),
                           (1, {"usage": response("x", 0)["usage"]}),
                           (2, {"usage": response("x", None)["usage"]})):
            altered = deepcopy(replies)
            altered[i].update(changes)
            with self.assertRaises(ValueError):
                trial.preflight(q, *altered)
        for changes in (dict(n=2), dict(temperature=1), dict(stream=True), dict(cache_prompt=True),
                        dict(messages=[]), dict(chat_template_kwargs={"enable_thinking": 1})):
            with self.assertRaises(ValueError):
                trial.preflight(dict(q, **changes), *replies)

    def test_first_only_with_shared_prefix_control(self):
        plan, on, off = workload()
        on[1]["cached_tokens"] = 5
        result = trial.analyze(plan, on, off)
        self.assertEqual((result["status"], result["exit_code"]), ("changed", 1))
        self.assertEqual(result["first_on_hits"], 1)
        self.assertEqual(result["matched_on_first_only_off_stable"],
                         dict(affected_only=1, both=0, neither=0, control_only=0))
        affected = result["groups"]["affected"]
        self.assertEqual(affected["within"]["on"]["first_vs_later"]["disagreements"], 3)
        self.assertEqual(affected["within"]["on"]["later_only"]["total"], 3)
        self.assertEqual(affected["across"]["of_those_off_matches_first_on"], 1)
        self.assertEqual(result["groups"]["control"]["across"]["all"]["disagreements"], 0)
        self.assertNotIn("private", json.dumps(result))

    def test_retried_and_failed_replies_cannot_pass_preflight_or_become_rows(self):
        q = request("one")
        first, repeat, off = [response(str(i), n) for i, n in enumerate((0, 140, 0))]
        for flag in (dict(retried=True), dict(attempt=2), dict(status_code=500)):
            bad = dict(repeat, **flag)
            with self.assertRaises(ValueError):
                trial.preflight(q, first, bad, off)
            with self.assertRaises(ValueError):
                trial.from_chat(probe_id="x", pass_number=2, condition="on",
                                settings={"runner": "private"}, request=q, response=bad,
                                outcome={"label": "A"})

    def test_exhaustive_three_pass_patterns_and_reused_objects(self):
        plan, on, off = workload(3)
        for flags in itertools.product((0, 1), repeat=6):
            def rows(log, state):
                shared = []
                for i, row in enumerate(log):
                    shared[:] = "BA" if not i % 2 and state[i // 2] else "AB"
                    yield dict(row, ranking=shared)
            r = trial.analyze(plan, rows(on, flags[:3]), rows(off, flags[3:]))
            a = r["groups"]["affected"]["across"]
            expected = flags[0] != flags[1] == flags[2] and len(set(flags[3:])) == 1
            self.assertEqual(a["on_first_only_off_stable"], int(expected))
            self.assertEqual(a["of_those_off_matches_first_on"], int(expected and flags[3] == flags[0]))
            self.assertEqual(a["all"]["disagreements"], sum(x != y for x, y in zip(flags, flags[3:])))
            self.assertEqual(r["exit_code"], int(len(set(flags)) != 1))

    def test_no_first_only_conclusion_from_two_passes(self):
        result = trial.analyze(*workload(2))
        self.assertIsNone(result["matched_on_first_only_off_stable"])
        self.assertIsNone(result["groups"]["affected"]["across"]["on_first_only_off_stable"])

    def test_incomplete_measurement_never_gives_verdict(self):
        for idx, field, bad, reason in (
                (0, "cached_tokens", 3, "on_session_not_cold"),
                (2, "cached_tokens", 0, "no_reuse_on_later_pass"),
                (1, "cached_tokens", None, "missing_cache_count"),
                (1, "fingerprint_sha256", "e" * 64, "fingerprint_changed"),
                (2, "prompt_tokens", 201, "prompt_length_changed")):
            plan, on, off = workload()
            on[idx][field] = bad
            result = trial.analyze(plan, on, off)
            self.assertIn(reason, result["reasons"])
            self.assertEqual(result["exit_code"], 2)
            self.assertNotIn("groups", result)
        plan, on, off = workload()
        off[0]["cached_tokens"] = 1
        self.assertIn("off_contaminated", trial.analyze(plan, on, off)["reasons"])
        off[0].pop("ranking")
        off[0]["invalid"] = True
        self.assertIn("invalid_outcome", trial.analyze(plan, on, off)["reasons"])
        self.assertIn("missing_observations", trial.analyze(plan, on, off[:-1])["reasons"])

    def test_no_swapped_repeated_unplanned_or_altered_rows(self):
        plan, on, off = workload()
        for field, bad in (("pass", True), ("id", "other"), ("cached_tokens", False),
                           ("request_sha256", "e" * 64), ("settings_sha256", "f" * 64),
                           ("response_id_sha256", off[0]["response_id_sha256"]),
                           ("ranking", ["A", "A"]), ("condition", "off"), ("prompt", "private")):
            altered = deepcopy(on)
            altered[0][field] = bad
            with self.assertRaises(st.InvalidInput):
                trial.analyze(plan, altered, off)
        for altered in (on[::-1], on[1:], on + on[:1], off, None, "", {}, 1):
            with self.assertRaises(st.InvalidInput):
                trial.analyze(plan, altered, off)
        with self.assertRaises(st.InvalidInput):
            trial.analyze(dict(plan, order=[on[0]["id"]] * 2), on, off)

    def test_explicit_zero_is_distinct_from_missing_or_null_details(self):
        q = request("counter")
        responses = [response(str(i), n) for i, n in enumerate((0, 32, 0))]
        for reply in responses:
            reply["choices"][0]["message"].update(refusal=None, annotations=None, audio=None,
                                                   function_call=None, reasoning_content=None,
                                                   tool_calls=[])
        self.assertEqual(trial.preflight(q, *responses)["exit_code"], 0)
        for details in ({}, {"prompt_tokens_details": None}, {"prompt_tokens_details": {}}):
            disabled = deepcopy(responses[-1])
            del disabled["usage"]["prompt_tokens_details"]
            disabled["usage"].update(details)
            with self.assertRaises(ValueError):
                trial.preflight(q, responses[0], responses[1], disabled)

    def test_cli_exit_codes_and_privacy(self):
        def run(*args):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = trial.main(list(map(str, args)))
            self.assertEqual(err.getvalue(), "")
            self.assertNotIn("private", out.getvalue())
            self.assertEqual(code, json.loads(out.getvalue())["exit_code"])
            return code

        with TemporaryDirectory() as root:
            files = [Path(root) / ("private-%d" % i) for i in range(4)]
            for path, value in zip(files, [request("x"), response("a", 0), response("b", 96),
                                           response("c", 0)]):
                path.write_text(json.dumps(value))
            self.assertEqual(run("preflight", *files), 0)
            self.assertEqual(run("preflight", *files[::-1]), 2)
            plan, on, off = workload()
            files[0].write_text(json.dumps(plan))
            self.assertEqual(run("validate", files[0]), 0)
            for path, rows in zip(files[1:], [on, off]):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(run("check", *files[:3]), 1)
            self.assertEqual(run("check", files[0], files[2], files[1]), 2)
            files[0].write_text('{"private":1,"private":2}')
            self.assertEqual(run("validate", files[0]), 2)
            self.assertEqual(run("private"), 2)

    def test_validate_job_offline_checks_the_entire_bound_design(self):
        def validate(code, *args):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(trial.main(["validate", str(plan_file), *map(str, args)]),
                                 code, out.getvalue())
            self.assertEqual(err.getvalue(), "")
            self.assertNotIn("private", out.getvalue())
            return json.loads(out.getvalue())

        with TemporaryDirectory() as root, patch("socket.socket", side_effect=AssertionError):
            job_file, plan_file = (Path(root) / ("private-" + name) for name in ("job", "plan"))
            job, key = serial_collect._example("routing", 3)
            job["settings"]["server_build"] = "private"
            job_file.write_text(json.dumps(job))
            legacy, _ = serial_collect.prepare(job)
            plan_file.write_text(json.dumps(legacy))
            self.assertNotIn("job_verified", validate(0))
            self.assertIn("expected_bound_plan", validate(2, "--job", job_file)["reasons"])
            plan, domains = serial_collect.prepare(job, trial_id="1" * 64)
            plan["answer_map_sha256"] = trial._answer_map_digest(key, domains)
            plan_file.write_text(json.dumps(plan))
            for changes in ({"passes": 4}, {"settings": {"engine": "private"}},
                            {"order": job["order"][::-1]}):
                job_file.write_text(json.dumps(dict(job, **changes)))
                self.assertIn("plan_changed", validate(2, "--job", job_file)["reasons"])
            other = deepcopy(job)
            other["requests"]["a1"]["messages"][0]["content"] += " private"
            job_file.write_text(json.dumps(other))
            self.assertIn("plan_changed", validate(2, "--job", job_file)["reasons"])
            job_file.write_text(json.dumps(job))
            self.assertTrue(validate(0, "--job", job_file)["job_verified"])
            self.assertNotIn("job_verified", validate(0))
            self.assertIn("duplicate_option",
                          validate(2, "--job", job_file, "--job", job_file)["reasons"])
            self.assertIn("plan_digest_mismatch",
                          validate(2, "--job", job_file, "--plan-sha256", "0" * 64)["reasons"])


if __name__ == "__main__":
    unittest.main()
