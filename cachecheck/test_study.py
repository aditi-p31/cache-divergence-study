"""Offline studies must preserve the unit of comparison and withhold invalid verdicts."""

import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import serial_trial as trial
import stability as st
import study


def run(site="private-left", *, pairs=1, passes=3, labels=(), legacy=False):
    groups, order, probes = [], [], {}
    for i in range(pairs):
        pair = {}
        for role in ("affected", "control"):
            k = "private-%s-%d" % (role, i)
            choices = dict(labels=["yes", "no"]) if i in labels else dict(candidates=list("ABC"))
            pair[role] = probes[k] = dict(id=k, request_sha256=trial.digest(k), **choices)
            order.append(k)
        groups.append(pair)
    plan = dict(schema_version=1, settings_sha256=trial.digest(site), pairs=groups,
                order=order, passes=passes)
    if not legacy:
        plan.update(schema_version=2, trial_id=trial.digest("trial-" + site))

    def rows(arm):
        for n in range(1, passes + 1):
            for k, probe in probes.items():
                result = dict(label="yes") if "labels" in probe else dict(ranking=list("ABC"))
                if not legacy:
                    result.update(plan_sha256=trial._plan_digest(plan), session_id=trial.digest([arm, site]))
                yield {"pass": n, "condition": arm, "id": k,
                       "prompt_tokens": 100, "cached_tokens": 80 if arm == "on" and n > 1 else 0,
                       "settings_sha256": plan["settings_sha256"], "request_sha256": probe["request_sha256"],
                       "fingerprint_sha256": trial.digest("fp-" + site),
                       "response_id_sha256": trial.digest([site, k, n, arm]), **result}
    return plan, list(rows("on")), list(rows("off"))


def key(plan):
    return {p["id"]: ("yes" if "labels" in p else list("ABC"))
            for pair in plan["pairs"] for p in pair.values()}


def pattern(data, index=0, a="ACB", b="ABC"):
    for row in data[1]:
        if row["id"] == data[0]["order"][index]:
            row["ranking"] = list(a if row["pass"] == 1 else b)


class Study(unittest.TestCase):
    def test_installed_recording_and_direction(self):
        demo = study._demo()
        r = demo["report"]
        self.assertEqual((demo["exit_code"], r["exit_code"], r["quality"]), (0, 1, "errors"))
        m = r["sites"]["left"]["metrics"]
        self.assertEqual([m[x]["disagreements"] for x in ("ranking", "winner", "top_k")], [3, 0, 3])
        self.assertEqual(m["ranking"]["quality"]["neither_correct"], 8)
        self.assertEqual(r["comparison"]["matched_same_transition_and_off"]["affected_only"], 1)
        self.assertIn("legacy_rows_not_bound_to_plan", r["warnings"])

    def test_stable_wrong_requires_review_only_with_key(self):
        data = run()
        wrong = dict.fromkeys(data[0]["order"], list("ACB"))
        result = study.analyze(*data)
        self.assertEqual((result["status"], result["quality"], result["exit_code"]), ("stable", "unscored", 0))
        self.assertIn("accuracy_not_scored", result["warnings"])
        result = study.analyze(*data, answers=wrong)
        self.assertEqual((result["status"], result["exit_code"]), ("incorrect", 1))
        self.assertEqual(result["sites"]["left"]["serial_status"], "stable")
        self.assertEqual(result["sites"]["left"]["metrics"]["winner"]["quality"]["both_correct"], 6)
        self.assertEqual(study.analyze(*data, answers=key(data[0]))["quality"], "correct")

    def test_mixed_domains_paired_losses_cannot_cancel(self):
        plan, on, off = run(pairs=2, labels=(1,))
        on[0]["ranking"] = list("BAC")  # winner, same top two
        off[1]["ranking"] = list("ACB")  # same winner, different top two
        on[2]["label"] = "no"
        off[2]["label"] = "no"
        metrics = study.analyze(plan, on, off, answers=key(plan), top_k=2)["sites"]["left"]["metrics"]
        self.assertEqual(metrics["ranking"]["quality"], dict(on_correct=5, off_correct=5, both_correct=4,
                         neither_correct=0, on_gains=1, on_losses=1))
        self.assertEqual(metrics["winner"]["quality"]["on_losses"], 1)
        self.assertEqual(metrics["top_k"]["quality"]["on_gains"], 1)
        self.assertEqual(metrics["top_k"]["quality"]["on_losses"], 0)
        self.assertEqual(metrics["label"]["disagreements"], 0)
        self.assertEqual(metrics["label"]["within_off_changed_probes"], 1)
        self.assertEqual(metrics["label"]["quality"]["neither_correct"], 1)
        self.assertEqual(metrics["ranking"]["changed_probes"], 2)

    def test_exact_minimum_per_later_enabled_request(self):
        plan, on, off = run()
        on[1]["cached_tokens"] = 1
        for row in on + off:
            if row["id"] == plan["order"][1]:
                row["prompt_tokens"] = 300
                if row["cached_tokens"] > 1:
                    row["cached_tokens"] = 270
        r = study.analyze(plan, on, off, min_reuse_percent=80)
        self.assertEqual(r["exit_code"], 0)
        site = r["sites"]["left"]
        self.assertEqual(site["reuse_by_pass"]["on"][0]["token_percent"], 0.25)
        self.assertEqual(site["reuse_by_pass"]["on"][1]["token_percent"], 87.5)
        self.assertEqual(site["reuse_by_pass"]["off"][1]["token_percent"], 0)
        on[2]["cached_tokens"] = 79
        r = study.analyze(plan, on, off, min_reuse_percent=80)
        self.assertEqual((r["exit_code"], r["reasons"]), (2, ["insufficient_reuse"]))
        self.assertEqual(r["detail"]["reuse_by_pass"]["on"][1]["below_minimum"], 1)
        self.assertNotIn("metrics", str(r))

    def test_equal_counts_on_disjoint_probes(self):
        left, right = run(pairs=2), run("private-right", pairs=2)
        pattern(left)
        pattern(right, 2)
        summary = study.analyze(*left, other=right)["comparison"]
        self.assertTrue(summary["settings_differ"])
        a = summary["groups"]["affected"]
        self.assertEqual(a["any_change"], dict(left_only=1, right_only=1, both=0, neither=0))
        self.assertEqual(a["first_only"]["both"], 0)
        self.assertEqual(a["on_off_split"]["both"], 0)
        self.assertEqual(summary["matched_same_transition_and_off"]["neither"], 2)

    def test_equal_aggregates_can_hide_different_inputs_and_exposure(self):
        left, right = run(pairs=2), run("private-right", pairs=2)
        right[0]["settings_sha256"] = left[0]["settings_sha256"]
        for data, lengths, hit in ((left, [100, 100, 200, 200], 2), (right, [200, 200, 100, 100], 1)):
            plan, on, off = data
            for row in on + off:
                row["settings_sha256"] = plan["settings_sha256"]
                row["plan_sha256"] = trial._plan_digest(plan)
                row["prompt_tokens"] = lengths[plan["order"].index(row["id"])]
                if row["cached_tokens"]:
                    row["cached_tokens"] = 4 * row["prompt_tokens"] // 5
            on[hit]["cached_tokens"] = 40
        options = dict(other=right, answers=key(left[0]), min_reuse_percent=80)
        result = study.analyze(*left, **options)
        self.assertEqual((result["status"], result["quality"], result["exit_code"]), ("stable", "correct", 0))
        self.assertFalse(result["comparison"]["settings_differ"])
        self.assertEqual(result["sites"]["left"]["reuse_by_pass"], result["sites"]["right"]["reuse_by_pass"])
        issues = {"cross_site_prompt_length_changed", "cross_site_first_pass_exposure_changed",
                  "cross_site_fingerprint_different"}
        self.assertTrue(issues <= set(result["warnings"]))
        expected = dict(probes=4, prompt_length_mismatches=4, first_pass_exposure_mismatches=2,
                        fingerprint="different", required=False)
        self.assertEqual(result["comparison"]["input_coverage"], expected)
        strict = study.analyze(*left, **options, require_matched_inputs=True)
        self.assertEqual((strict["status"], strict["exit_code"]), ("inconclusive", 2))
        self.assertEqual(set(strict["reasons"]), issues)
        self.assertEqual(strict["detail"]["input_coverage"], dict(expected, required=True))
        self.assertNotIn("comparison", strict)
        self.assertNotIn("sites", strict)
        self.assertNotIn("private", str(strict))
        self.assertNotIn(left[1][0]["fingerprint_sha256"], str(strict))

    def test_required_match_accepts_other_settings_and_positive_depths(self):
        left, right = run(), run("private-right")
        for row in right[1] + right[2]:
            row["fingerprint_sha256"] = left[1][0]["fingerprint_sha256"]
        left[1][1]["cached_tokens"], right[1][1]["cached_tokens"] = 1, 75
        result = study.analyze(*left, other=right, require_matched_inputs=True)
        self.assertEqual(result["exit_code"], 0)
        self.assertTrue(result["comparison"]["settings_differ"])
        self.assertEqual(result["comparison"]["input_coverage"], dict(
            required=True, probes=2, prompt_length_mismatches=0, first_pass_exposure_mismatches=0,
            fingerprint="match"))
        left[1][1]["cached_tokens"] = 0
        strict = study.analyze(*left, other=right, require_matched_inputs=True)
        self.assertEqual(strict["reasons"], ["cross_site_first_pass_exposure_changed"])
        right[1][1]["cached_tokens"] = 0
        for row in right[1] + right[2]:
            if row["id"] == right[0]["order"][0]:
                row["prompt_tokens"] += 1
        strict = study.analyze(*left, other=right, require_matched_inputs=True)
        self.assertEqual(strict["reasons"], ["cross_site_prompt_length_changed"])

    def test_absent_fingerprint_never_counts_as_a_match(self):
        left, right = run(), run("private-right")
        for data in (left, right):  # first missing at one site, then both
            for row in data[1] + data[2]:
                row["fingerprint_sha256"] = trial.digest(None)
            default = study.analyze(*left, other=right)
            self.assertEqual(default["comparison"]["input_coverage"]["fingerprint"], "unknown")
            self.assertIn("cross_site_fingerprint_unknown", default["warnings"])
            strict = study.analyze(*left, other=right, require_matched_inputs=True)
            self.assertEqual(strict["exit_code"], 2)
            self.assertEqual(strict["reasons"], ["cross_site_fingerprint_unknown"])
        with self.assertRaises(st.InvalidInput):
            study.analyze(*left, require_matched_inputs=True)
        with self.assertRaises(st.InvalidInput):
            study.analyze(*left, other=right, require_matched_inputs=1)

    def test_pattern_overlap_is_not_direction_or_exposure_agreement(self):
        left, right = run(pairs=4), run("private-right", pairs=4)
        for i in range(8):
            pattern(left, i)
            pattern(right, i)
        pattern(right, 2, "ABC", "ACB")
        pattern(right, 4, "BAC", "CAB")
        for row in right[2]:
            if row["id"] == right[0]["order"][6]:
                row["ranking"] = list("CBA")
        right[1][1]["cached_tokens"] = 15
        compared = study.analyze(*left, other=right)["comparison"]
        self.assertEqual(compared["groups"]["affected"]["first_only"], dict(
            left_only=0, right_only=0, both=4, neither=0, same_transition=2, reversed_transition=1,
            other_transition=1, same_transition_and_off=1, same_transition_and_off_cold_first=1))
        self.assertEqual(compared["groups"]["control"]["first_only"]["same_transition_and_off_cold_first"], 3)
        self.assertEqual(compared["matched_same_transition_and_off"],
                         dict(both=1, affected_only=0, control_only=3, neither=0))

    def test_two_pass_and_cross_site_only_changes(self):
        left, right = run(passes=2), run("private-right", passes=2)
        for row in right[1] + right[2]:
            row["ranking"] = list("CAB")
        result = study.analyze(*left, other=right)
        self.assertEqual(result["status"], "changed")
        self.assertTrue(all(s["serial_status"] == "stable" for s in result["sites"].values()))
        self.assertIsNone(result["comparison"]["groups"]["control"]["first_only"])
        self.assertIsNone(result["comparison"]["matched_same_transition_and_off"])

    def test_incompatible_design_suppresses_comparison(self):
        left = run()
        for what in ("role", "order", "domain", "request", "schema", "passes"):
            right = run("private-right", passes=4 if what == "passes" else 3, legacy=what == "schema")
            p = right[0]["pairs"][0]
            if what == "role":
                p["affected"], p["control"] = p["control"], p["affected"]
            if what == "order":
                right[0]["order"].reverse()
            if what == "domain":
                p["affected"]["candidates"].reverse()
            if what == "request":
                p["control"]["request_sha256"] = "0" * 64
            with self.subTest(what), self.assertRaisesRegex(st.InvalidInput, "incompatible_plans"):
                study.analyze(*left, other=right)

    def test_duplicate_sessions_and_responses(self):
        left, right = run(), run("private-right")
        with self.assertRaisesRegex(st.InvalidInput, "response_id_reused"):
            study.analyze(*left, other=left)
        right[0]["trial_id"] = left[0]["trial_id"]
        for row in right[1] + right[2]:
            row["plan_sha256"] = trial._plan_digest(right[0])
        self.assertIn("same_trial_id", study.analyze(*left, other=right)["warnings"])
        for row in right[1]:
            row["session_id"] = left[2][0]["session_id"]
        with self.assertRaisesRegex(st.InvalidInput, "session_reused"):
            study.analyze(*left, other=right)

    def test_bound_rows_and_generators(self):
        plan, on, off = run()
        result = study.analyze(plan, iter(on), iter(off))
        self.assertTrue(result["sites"]["left"]["plan_bound"])
        for field, reason in (("plan_sha256", "plan_digest_mismatch"), ("session_id", "mixed_sessions")):
            changed = [*on[:-1], dict(on[-1], **{field: "0" * 64})]
            with self.assertRaisesRegex(st.InvalidInput, reason):
                study.analyze(plan, changed, off)
        p = plan["pairs"][0]
        p["control"], p["affected"] = p["affected"], p["control"]
        with self.assertRaisesRegex(st.InvalidInput, "plan_digest_mismatch"):
            study.analyze(plan, on, off)

    def test_same_or_opposite_split_sequences(self):
        left, right = run(), run("private-right")
        for site in (left, right):
            for row in site[1]:
                row["ranking"] = list("CBA")
        for row in right[1] + right[2]:
            if row["id"] == right[0]["order"][1]:
                row["ranking"].reverse()
        groups = study.analyze(*left, other=right)["comparison"]["groups"]
        self.assertEqual(groups["affected"]["on_off_split"]["same_sequences"], 1)
        self.assertEqual(groups["control"]["on_off_split"]["reversed_sequences"], 1)

    def test_bad_rows_and_options(self):
        left = run()
        for option in (dict(top_k=True), dict(top_k=4), dict(min_reuse_percent=0),
                       dict(min_reuse_percent=1.5), dict(answers={}), dict(answers=key(run(labels=(0,))[0]))):
            with self.assertRaises(st.InvalidInput):
                study.analyze(*left, **option)
        with self.assertRaises(st.InvalidInput):
            study.analyze(*run(labels=(0,)), top_k=1)
        for issue in ("missing", "invalid", "unknown"):
            right = run("private-right")
            if issue == "missing":
                right[1].pop()
            if issue == "invalid":
                del right[1][2]["ranking"]
                right[1][2]["invalid"] = True
            if issue == "unknown":
                right[1][0]["cached_tokens"] = None
            r = study.analyze(*left, other=right)
            self.assertEqual((r["site"], r["exit_code"]), ("right", 2))
            self.assertNotIn("comparison", r)
            self.assertNotIn("metrics", str(r))

    def test_cli_private_output_and_pinned_files(self):
        def cli(expected, *args):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = study.main(list(map(str, args)))
            self.assertEqual(err.getvalue(), "")
            self.assertNotIn("private", out.getvalue())
            report = json.loads(out.getvalue())
            self.assertEqual((code, report["exit_code"]), (expected, expected))
            return report

        with TemporaryDirectory() as tmp:
            left, right = run(), run("private-right")
            files = [Path(tmp) / ("private-%d" % i) for i in range(7)]
            for f, obj in zip(files, left + right + (key(left[0]),)):
                rows = obj if type(obj) is list else [obj]
                f.write_text("".join(json.dumps(row) + "\n" for row in rows))
            def digest(i):
                return sha256(files[i].read_bytes()).hexdigest()

            pins = ["--plan-sha256", digest(0), "--other-plan-sha256", digest(3)]
            ref = ["--answers", files[6], "--answers-sha256", digest(6)]
            self.assertTrue(cli(0, "compare", *files[:6], *pins, *ref)["plans_pinned"])
            strict = cli(2, "compare", *files[:6], *pins, *ref, "--require-matched-inputs")
            self.assertEqual(strict["reasons"], ["cross_site_fingerprint_different"])
            self.assertTrue(strict["detail"]["input_coverage"]["required"])
            cli(2, "check", *files[:3], "--require-matched-inputs")
            self.assertFalse(cli(0, "check", *files[:3])["plans_pinned"])
            for args in (pins[:2], ref[:2], ref[2:], ["--top-k", "1", "--top-k=2"]):
                cli(2, "compare", *files[:6], *args)
            for args in (["--min-reuse-percent", "100", "--min-reuse-percent=1"],
                         [*pins, "--plan-sha256", "0" * 64], [*ref, "--answers-sha256", "0" * 64]):
                error = cli(2, "compare", *files[:6], *args)
                self.assertEqual(error["reasons"], ["repeated_option"])
            files[6].write_text('{"private":0,"private":0}')
            cli(2, "check", *files[:3], *ref)
            cli(2, "check", *files[:3], *ref[:-1], digest(6))
            files[0].write_text(files[0].read_text() + " ")
            cli(2, "compare", *files[:6], *pins)
            for raw in (b'{"id":"private","id":"private"}', b'\xff', b'\n', b'null', b'[]'):
                files[1].write_bytes(raw)
                cli(2, "check", *files[:3])
            files[1].unlink()
            cli(2, "check", *files[:3])


if __name__ == "__main__":
    unittest.main()
