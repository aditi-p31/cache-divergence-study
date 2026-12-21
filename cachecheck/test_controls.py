"""Closed-form checks and negative controls for the matched trial."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import controls as cc


EXAMPLE = Path(__file__).resolve().parent / "examples" / "controls"


def digest(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def trial(blocks=4, pairs=1):
    plan = dict(schema_version=1, settings_sha256=digest("fixed"), blocks=blocks, pairs=[])
    requests = {}
    for i in range(pairs):
        pair = {}
        for group in ("affected", "control"):
            key = "private-" + group + str(i)
            requests[key] = digest(key)
            pair[group] = dict(id=key, request_sha256=requests[key], labels=["amber", "teal"])
        plan["pairs"].append(pair)
    rows = []
    for index, (block, key, condition) in enumerate(cc.schedule(plan)):
        row = dict(block=block, id=key, condition=condition, response_id_sha256=digest(index),
                   settings_sha256=plan["settings_sha256"], request_sha256=requests[key],
                   prompt_tokens=10000, cached_tokens=10000 if condition == "on" else 0)
        if condition != "prime":
            row["label"] = "amber"
        rows.append(row)
    return plan, rows


class Schedule(unittest.TestCase):
    def test_balanced_and_adjacent(self):
        for blocks in (2, 4, 6, 10, 128):
            plan, _ = trial(blocks, pairs=5)
            order = list(cc.schedule(plan))
            self.assertEqual(len(order), blocks * 30)
            self.assertEqual(len(set(order)), len(order))
            first = {}
            for index in range(0, len(order), 3):
                triple = order[index:index + 3]
                b, k, c = triple[0]
                self.assertEqual([(v[0], v[1]) for v in triple], [(b, k)] * 3)
                expected = ["prime", "on", "off"] if c == "prime" else ["off", "prime", "on"]
                self.assertEqual([v[2] for v in triple], expected)
                first.setdefault(k, []).append(c)
                if index % 6 == 0:
                    self.assertNotEqual(c, order[index + 3][2])
            self.assertEqual(len(first), 10)
            for starts in first.values():
                self.assertEqual(starts.count("prime"), blocks // 2)
                self.assertEqual(starts.count("off"), blocks // 2)
            self.assertEqual([k for b, k, c in order if c == "on" and b == 2][:2],
                             ["private-control0", "private-affected0"])
            self.assertNotEqual(order[0][2], order[6][2])

    def test_reject_invalid_design(self):
        plan, _ = trial()
        for field, bad in (("blocks", (True, 0, 1, 3, 130, 4.0, "4")),
                           ("schema_version", (False, True, 1.0, "1", 2)),
                           ("settings_sha256", ("a" * 63, "x" * 64, "A" * 64, 7, [])),
                           ("pairs", (None, [], [None], [{}], plan["pairs"] * 5001))):
            for value in bad:
                with self.subTest(field=field), self.assertRaises(cc.st.InvalidInput):
                    cc.schedule({**plan, field: value})
        for probe in (dict(labels=["a"]), dict(labels=["a", "a"]),
                      dict(labels=["a", "b", "c"]), dict(id="private-control0"), dict(id=[]),
                      dict(request_sha256="bad"), dict(request_sha256=digest("private-control0")),
                      dict(candidates=["x", "y"]), dict(extra="secret")):
            changed = deepcopy(plan)
            changed["pairs"][0]["affected"].update(probe)
            with self.subTest(probe=probe), self.assertRaises(cc.st.InvalidInput):
                cc.schedule(changed)
        control = plan["pairs"][0]["control"]
        control["candidates"] = control.pop("labels")
        with self.assertRaisesRegex(cc.st.InvalidInput, "unmatched_choices"):
            cc.schedule(plan)


class Results(unittest.TestCase):
    def test_stable_and_no_shared_values_leak(self):
        plan, rows = trial()
        result = cc.analyze(plan, iter(rows))
        self.assertEqual((result["exit_code"], result["status"]), (0, "stable"))
        self.assertEqual(result["coverage"], dict(expected=24, observed=24, partial_on_hits=0,
                         verified_cache_counts=dict(prime=8, on=8, off=8)))
        self.assertEqual(result["matched_repeatable_splits"]["neither"], 1)
        self.assertIn("cache_cause_unverified", result["warnings"])
        self.assertEqual(result["tool_version"], cc.__version__)
        for key in ("private-", "amber", "teal", "10000", digest(0), digest("fixed")):
            self.assertNotIn(key, json.dumps(result))

    def test_all_four_block_binary_sequences(self):
        plan, rows = trial()
        for assignments in itertools.product(["teal", "amber"], repeat=8):
            on, off = assignments[:4], assignments[4:]
            for r in rows:
                if r["id"] == "private-affected0" and r["condition"] != "prime":
                    r["label"] = (on if r["condition"] == "on" else off)[r["block"] - 1]
            report = cc.analyze(plan, rows)
            self.assertEqual(report["exit_code"], int(len(set(assignments)) > 1))
            affected = report["groups"]["affected"]
            across = affected["across"]
            self.assertEqual(across["changed_probes"], int(on != off))
            self.assertEqual(across["repeatable_splits"],
                             int(on != off and len(set(on)) == len(set(off)) == 1))
            for name, indices in (("on_first", (0, 3)), ("off_first", (1, 2)), ("all", range(4))):
                self.assertEqual(across[name]["total"], len(indices))
                self.assertEqual(across[name]["disagreements"], sum(on[i] != off[i] for i in indices))
            for name, seq in (("on", on), ("off", off)):
                within = affected["within"][name]
                self.assertEqual(within["changed_probes"], int(len(set(seq)) > 1))
                self.assertEqual(within["all"]["total"], 6)
                self.assertEqual(within["all"]["disagreements"],
                                 sum(a != b for a, b in itertools.combinations(seq, 2)))
                self.assertEqual(within["first_vs_later"]["disagreements"],
                                 sum(a != seq[0] for a in seq[1:]))
            self.assertEqual(report["groups"]["control"]["across"]["changed_probes"], 0)

    def test_matched_counts_and_mixed_tasks(self):
        plan, rows = trial(pairs=4)
        for row in rows:
            if row["condition"] == "on" and row["id"] in (
                    "private-affected0", "private-affected1", "private-control1", "private-control2"):
                row["label"] = "teal"
            if row["id"].endswith("3") and row["condition"] != "prime":
                row.pop("label")
                row["ranking"] = ["one", "two"]
        for p in plan["pairs"][3].values():
            p["candidates"] = ["one", "two"]
            p.pop("labels")
        result = cc.analyze(plan, rows)
        self.assertEqual(result["matched_repeatable_splits"],
                         dict(neither=1, affected_only=1, control_only=1, both=1))
        for group in result["groups"].values():
            self.assertEqual(group["probes"], 4)
            self.assertEqual(group["across"]["repeatable_splits"], 2)
            self.assertEqual(group["across"]["all"], dict(disagreements=8, total=16, percent=50.0))
            self.assertEqual(group["within"]["off"]["all"]["total"], 24)

    def test_iterator_reusing_rankings(self):
        plan, rows = cc._example()

        def generate():
            for row in rows:
                yield row
                if "ranking" in row:
                    row["ranking"][:] = list("ABC")
        self.assertEqual(cc.analyze(plan, generate())["matched_repeatable_splits"]["affected_only"], 1)


class DataQuality(unittest.TestCase):
    def test_inconclusive_results_withhold_all_comparisons(self):
        for index, change, reason in ((0, dict(cached_tokens=1), "prime_contaminated"),
                                      (1, dict(cached_tokens=0), "no_on_hit"),
                                      (2, dict(cached_tokens=1), "off_contaminated"),
                                      (0, dict(cached_tokens=None), "missing_cache_count"),
                                      (1, dict(prompt_tokens=10001), "prompt_length_changed"),
                                      (2, dict(invalid=True), "invalid_outcome"),
                                      (0, None, "missing_observations"),
                                      (1, None, "missing_observations"),
                                      (-1, None, "missing_observations")):
            with self.subTest(index=index, reason=reason):
                plan, rows = trial()
                if change is None:
                    rows.pop(index)
                else:
                    if "invalid" in change:
                        rows[index].pop("label")
                    rows[index].update(change)
                report = cc.analyze(plan, rows)
                self.assertEqual((report["status"], report["exit_code"]), ("inconclusive", 2))
                self.assertEqual(report["reasons"], [reason])
                self.assertNotIn("groups", report)
                self.assertNotIn("matched_repeatable_splits", report)
        self.assertEqual(cc.analyze(plan, [])["coverage"]["observed"], 0)

    def test_reject_malformed_observations(self):
        plan, valid = trial()
        bad_cases = dict(block=(True, 1.0, "1", 0, 5), id=(None, [], "other"),
                         condition=("cold", [], {}), prompt_tokens=(False, 0, 1.2, 2**31, None),
                         cached_tokens=(True, -1, 10001, "0", 1.2),
                         response_id_sha256=(digest(0), [], "reused", None),
                         settings_sha256=(None, digest("other")), request_sha256=(digest("other"),),
                         label=("missing", [], None), invalid=(True, False), extra=(1,))
        bad_cases["pass"] = (1, 3, "other")
        for field, values in bad_cases.items():
            for value in values:
                rows = valid[:]
                rows[1] = {**rows[1], field: value}
                with self.subTest(field=field, value=value), self.assertRaises(cc.st.InvalidInput):
                    cc.analyze(plan, rows)
        bad = valid[:]
        bad[0] = dict(bad[0], label="teal")
        for rows in (None, 2, {}, b"", "", [None], [{}], valid[::-1], valid + valid[:1], bad):
            with self.assertRaises(cc.st.InvalidInput):
                cc.analyze(plan, rows)
        plan, rows = cc._example()
        rows[1]["ranking"] = ["A", "B", "A"]
        with self.assertRaisesRegex(cc.st.InvalidInput, "invalid_permutation"):
            cc.analyze(plan, rows)


class Commands(unittest.TestCase):
    def run_cli(self, expected, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cc.main([str(a) for a in args])
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(code, expected)
        for token in ("alpha", "beta", "private", "secret"):
            self.assertNotIn(token, out.getvalue())
        report = json.loads(out.getvalue())
        self.assertEqual(report["exit_code"], code)
        return report

    def test_demo_and_example_files(self):
        demo = self.run_cli(0, "demo")
        self.assertEqual(demo["source"], "synthetic")
        plan = EXAMPLE / "plan.json"
        result = self.run_cli(1, "check", plan, EXAMPLE / "observations.jsonl")
        self.assertEqual(result, demo["report"])
        self.assertEqual(result["coverage"]["partial_on_hits"], 4)
        self.assertEqual(result["matched_repeatable_splits"]["affected_only"], 1)
        self.assertIsNone(result["groups"]["control"]["within"]["on"]["later_only"]["percent"])
        order = self.run_cli(0, "schedule", plan)["schedule"]
        self.assertEqual(len(order), 12)
        self.assertEqual(order[0], dict(position=1, block=1, condition="prime"))
        self.assertEqual(order[-1], dict(position=1, block=2, condition="on"))

    def test_invalid_files_and_arguments(self):
        for args in ((), ("demo", "secret"), ("check", "secret", "private"), ("schedule", EXAMPLE)):
            self.assertEqual(self.run_cli(2, *args)["status"], "invalid_input")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "private-results"
            for bad in (b'{"id":"secret","id":"secret"}', b'{"bad":NaN}', b"\xff", b"\n", b"1.0"):
                path.write_bytes(bad)
                result = self.run_cli(2, "check", EXAMPLE / "plan.json", path)
                self.assertEqual(result["status"], "invalid_input")
            path.write_bytes(b"")
            result = self.run_cli(2, "check", EXAMPLE / "plan.json", path)
            self.assertEqual(result["status"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
