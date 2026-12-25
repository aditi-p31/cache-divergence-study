"""Synthetic end-to-end and arithmetic checks for the offline stability report."""

import contextlib
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import stability as st


EXAMPLE = Path(__file__).resolve().parent / "examples" / "stability"
PLAN = {"passes": 2, "probes": [{"id": "private-id", "candidates": ["left", "right"]}]}
ROW = {"id": "private-id", "pass": 1, "ranking": ["left", "right"]}


def categorical(*samples):
    probes, rows = [], []
    for i, sample in enumerate(samples):
        key = "probe-" + str(i)
        probes.append(dict(id=key, labels=list("abc")))
        for index, value in enumerate(sample, 1):
            if value == "-":
                continue
            outcome = {"invalid": True} if value == "!" else {"label": value}
            rows.append({"id": key, "pass": index, **outcome})
    return dict(passes=len(samples[0]), probes=probes), rows


class Statistics(unittest.TestCase):
    def test_ranking_and_label_mixed_order_independent(self):
        plan = json.loads((EXAMPLE / "plan.json").read_bytes())
        rows = [json.loads(line) for line in (EXAMPLE / "observations.jsonl").read_bytes().splitlines()]
        result = st.analyze(plan, reversed(rows), locations=True)
        self.assertEqual(result, st.check(EXAMPLE / "plan.json", EXAMPLE / "observations.jsonl",
                                          locations=True))
        self.assertEqual(result["changed_probes"], 2)
        comparisons = result["comparisons"]
        self.assertEqual(comparisons["all"], dict(disagreements=6, total=12, percent=50))
        self.assertEqual(comparisons["first_vs_later"], dict(disagreements=4, total=6, percent=66.666667))
        self.assertEqual(comparisons["later_only"], dict(disagreements=2, total=6, percent=33.333333))
        self.assertEqual(result["locations"], [
            dict(position=1, pattern="first_only", groups=[1, 2, 2, 2]),
            dict(position=2, pattern="later_outlier", groups=[1, 1, 2, 1]),
        ])
        self.assertIn("pairs_share_probes", result["warnings"])
        self.assertIn("cache_cause_unverified", result["warnings"])

    def test_five_pass_first_only_and_stable(self):
        result = st.analyze(*categorical("abbbb", "aaaaa", "ccccc", "bbbbb"))
        self.assertEqual((result["status"], result["exit_code"]), ("changed", 1))
        self.assertEqual(result["patterns"]["first_only"], 1)
        self.assertEqual(result["patterns"]["stable"], 3)
        self.assertEqual(result["changed_probes"], 1)
        self.assertEqual(result["comparisons"]["all"], dict(disagreements=4, total=40, percent=10))
        self.assertEqual(result["comparisons"]["later_only"], dict(disagreements=0, total=24, percent=0))
        self.assertNotIn("locations", result)

    def test_two_pass_change_has_no_outlier_or_later_pair(self):
        result = st.analyze(*categorical("ab", "aa"))
        self.assertEqual(result["patterns"], dict(stable=1, two_pass_change=1, first_only=0,
                                                   later_outlier=0, other=0))
        comparisons = result["comparisons"]
        self.assertEqual(comparisons["later_only"], dict(disagreements=0, total=0, percent=None))
        self.assertEqual(comparisons["all"], comparisons["first_vs_later"])

    def test_long_rankings_and_unmodified_unicode_labels(self):
        candidates = [str(i) for i in range(1024)]
        swapped = candidates[:-2] + candidates[-2:][::-1]
        labels = ["café", "cafe\u0301"]
        plan = dict(passes=3, probes=[dict(id="p", candidates=candidates), dict(id="q", labels=labels)])
        rows = [{"id": "p", "pass": i, "ranking": swapped if i == 3 else candidates} for i in (1, 2, 3)]
        rows.extend({"id": "q", "pass": i, "label": labels[i == 1]} for i in (1, 2, 3))
        report = st.analyze(plan, iter(rows))
        self.assertEqual(report["changed_probes"], 2)
        self.assertEqual(report["patterns"]["first_only"], 1)
        self.assertEqual(report["patterns"]["later_outlier"], 1)
        self.assertEqual(report["comparisons"]["all"]["disagreements"], 4)

    def test_pattern_partition(self):
        result = st.analyze(*categorical("abbbb", "aaaab", "aabaa", "aabba", "abcbb", "aaaaa"))
        self.assertEqual(result["patterns"], dict(stable=1, two_pass_change=0, first_only=1,
                                                   later_outlier=2, other=2))
        self.assertEqual(result["changed_probes"], 5)

    def test_pair_counts_across_every_short_ternary_sequence(self):
        for n in range(2, 7):
            for seq in itertools.product("abc", repeat=n):
                report = st.analyze(*categorical(seq))
                pairs = {(i + 1, j + 1): int(seq[i] != seq[j])
                         for i in range(n) for j in range(i + 1, n)}
                totals = report["comparisons"]
                self.assertEqual({(p["left"], p["right"]): p["disagreements"]
                                  for p in totals["by_pair"]}, pairs)
                self.assertEqual(totals["all"]["total"], n * (n - 1) // 2)
                self.assertEqual(totals["all"]["disagreements"], sum(pairs.values()))
                first = n - seq.count(seq[0])
                self.assertEqual(totals["first_vs_later"]["disagreements"], first)
                self.assertEqual(totals["later_only"]["disagreements"], sum(pairs.values()) - first)
                self.assertEqual(report["exit_code"], int(len(set(seq)) != 1))

    def test_missing_invalid_and_fully_absent_probes(self):
        result = st.analyze(*categorical("abb", "ab-", "!!c", "---"), locations=True)
        self.assertEqual((result["status"], result["exit_code"]), ("inconclusive", 2))
        self.assertEqual(result["reasons"], ["missing_observations", "invalid_observations"])
        coverage = result["coverage"]
        self.assertEqual(coverage["planned_probes"], 4)
        self.assertEqual(coverage["complete_probes"], 1)
        self.assertEqual([coverage[k] for k in ("expected", "observed", "valid", "missing", "invalid")],
                         [12, 8, 6, 4, 2])
        self.assertEqual(coverage["by_pass"][1], {"pass": 2, "valid": 2, "invalid": 1, "missing": 1})
        self.assertEqual(result["changed_probes"], 1)
        self.assertEqual(result["comparisons"]["all"], dict(disagreements=2, total=3, percent=66.666667))
        self.assertEqual(result["locations"][-1],
                         dict(position=4, pattern="incomplete", missing=[1, 2, 3], invalid=[]))
        self.assertEqual(result["locations"][2]["invalid"], [1, 2])

    def test_partial_stable_and_zero_complete_never_pass(self):
        for sample in ("aa-", "aa!", "---"):
            self.assertEqual(st.analyze(*categorical("aaa", sample))["exit_code"], 2)
            result = st.analyze(*categorical(sample))
            self.assertEqual(result["exit_code"], 2)
            self.assertEqual(result["comparisons"]["all"], dict(disagreements=0, total=0, percent=None))


class ChangeRange(unittest.TestCase):
    def test_failed_verdict_and_failed_call_are_different(self):
        for gap in ("!", "-"):
            args = categorical("aaaaa", "bbbbb", "aaaab", "aaaa" + gap, "bbbb" + gap)
            ordinary = st.analyze(*args, locations=True)
            report = st.analyze(*args, locations=True, change_range=True)
            self.assertEqual(report.pop("change_range"), dict(
                planned_probes=5, minimum_changed=1, maximum_changed=3, minimum_percent=20,
                maximum_percent=60, incomplete_with_observed_change=0, unresolved_probes=2))
            self.assertEqual(report, ordinary)
            self.assertEqual((report["exit_code"], report["changed_probes"]), (2, 1))
            self.assertEqual(report["coverage"]["complete_probes"], 3)

    def test_an_observed_difference_cannot_be_undone_by_a_missing_verdict(self):
        result = st.analyze(*categorical("ab!", "a-a", "---", "bbb", "abc"), change_range=True)
        self.assertEqual(result["change_range"], dict(
            planned_probes=5, minimum_changed=2, maximum_changed=4, minimum_percent=40,
            maximum_percent=80, incomplete_with_observed_change=1, unresolved_probes=2))

    def test_missing_ranking_blocks_a_verdict_even_if_change_is_certain(self):
        plan = dict(PLAN, passes=3)
        rows = [ROW, {**ROW, "pass": 3, "ranking": ["right", "left"]}]
        report = st.analyze(plan, reversed(rows), change_range=True)
        self.assertEqual(report["status"], "inconclusive")
        self.assertEqual(report["change_range"], dict(
            planned_probes=1, minimum_changed=1, maximum_changed=1, minimum_percent=100,
            maximum_percent=100, incomplete_with_observed_change=1, unresolved_probes=0))
        self.assertEqual(report["changed_probes"], 0)
        self.assertIsNone(report["comparisons"]["all"]["percent"])

    def test_complete_results_and_fractional_percent(self):
        for sample, status, pct in [("aaa", "stable", 0), ("aab", "changed", 33.333333)]:
            result = st.analyze(*categorical(sample, "aaa", "bbb"), change_range=True)
            self.assertEqual(result["status"], status)
            for key in ("minimum_percent", "maximum_percent"):
                self.assertEqual(result["change_range"][key], pct)

    def test_all_short_patterns_against_explicit_completions(self):
        for n in (2, 3, 4):
            for word in itertools.product("ab!-", repeat=n):
                possible = [c if c in "ab" else "abc" for c in word]
                events = [int(len(set(row)) > 1) for row in itertools.product(*possible)]
                data = st.analyze(*categorical(word), change_range=True)["change_range"]
                self.assertEqual((data["minimum_changed"], data["maximum_changed"]),
                                 (min(events), max(events)), word)

    def test_requested_range_still_rejects_invalid_inputs(self):
        with self.assertRaises(st.InvalidInput):
            st.analyze(PLAN, [ROW, ROW], change_range=True)
        with self.assertRaises(st.InvalidInput):
            st.analyze(PLAN, [], change_range=1)


class Validation(unittest.TestCase):
    def test_invalid_row_containers(self):
        for rows in (None, "", b"", {}, 3):
            with self.subTest(rows=rows), self.assertRaisesRegex(st.InvalidInput, "invalid_observations"):
                st.analyze(PLAN, rows)
        self.assertEqual(st.analyze(PLAN, iter([]))["status"], "inconclusive")

    def test_work_limits(self):
        # Exercise all three budgets before any observations are consumed.
        def labels(count):
            return [dict(id=str(i), labels=["a", "b"]) for i in range(count)]

        cases = [dict(passes=21, probes=labels(48000)),  # observations
                 dict(passes=128, probes=labels(1300)),  # pairs
                 dict(passes=128, probes=[dict(id=str(i), candidates=[str(j) for j in range(1024)])
                                          for i in range(39)])]  # ranking positions
        for plan in cases:
            with self.assertRaisesRegex(st.InvalidInput, "plan_too_large"):
                st.analyze(plan, [])

    def test_plan_must_fix_scope_and_disjoint_outcome_types(self):
        probe = PLAN["probes"][0]
        plans = [None, {}, dict(PLAN, extra=3), dict(PLAN, probes=[]), dict(PLAN, probes=[probe, probe]),
                 dict(PLAN, probes=[dict(probe, labels=["a", "b"])])]
        plans += [dict(PLAN, passes=n) for n in (True, 1, -1, 129, 2.0, "2")]
        for choices in (None, "ab", ["a"], ["a", "a"], ["a", 1], ["a", "b "], ["", "a"],
                        ["a", "x" * 129], ["a", "x\n"], ["a", "\ud800"]):
            plans.append(dict(PLAN, probes=[dict(probe, candidates=choices)]))
        for plan in plans:
            with self.subTest(plan=plan), self.assertRaises(st.InvalidInput):
                st.analyze(plan, [])
        with self.assertRaises(st.InvalidInput):
            st.analyze(PLAN, [ROW], locations="false")

    def test_reject_ties_and_candidate_drift_even_for_all_passes(self):
        for order in (None, "ab", [["left", "right"]], ["left", "left"], ["left"],
                      ["left", "new"], ["left", "right", "new"], ["left", ["right"]]):
            rows = [{**ROW, "ranking": order, "pass": i} for i in (1, 2)]
            with self.subTest(order=order), self.assertRaisesRegex(st.InvalidInput, "invalid_permutation"):
                st.analyze(PLAN, rows)

    def test_unknown_mixed_and_repeated_cells(self):
        invalid = {"id": "private-id", "pass": 1, "invalid": True}
        cases = [[ROW, ROW], [invalid, ROW], [invalid, invalid], [dict(ROW, id="other")],
                 [dict(ROW, invalid=True)], [dict(ROW, label="left")], [dict(invalid, invalid=1)],
                 [dict(invalid, invalid=False)], [None], [{}], [dict(ROW, id=[])], [dict(ROW, extra=0)]]
        cases += [[{**ROW, "pass": n}] for n in (None, True, 0, 3, 1.0, "1")]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(st.InvalidInput):
                st.analyze(PLAN, rows)
        for label in ("d", ["a"], False, None):
            plan, rows = categorical("aa")
            rows[1]["label"] = label
            with self.assertRaisesRegex(st.InvalidInput, "unknown_label"):
                st.analyze(plan, rows)


class TextOutcomes(unittest.TestCase):
    def setUp(self):
        self.probe = dict(id="private-item", text=True)
        self.plan = dict(passes=3, probes=[self.probe])

    def replies(self, *values):
        return [{"id": self.probe["id"], "pass": i, "text": v}
                for i, v in enumerate(values, 1)]

    def test_newlines_spacing_and_unicode_are_significant(self):
        for a, b in (("café", "cafe\u0301"), ("案内\n終了", "案内\r\n終了"),
                     ("🦉", "🦉 "), ("A", "a"), (" a", "a"), ("a", "a\n")):
            result = st.analyze(self.plan, reversed(self.replies(a, b, a)), locations=True)
            self.assertEqual(result["exit_code"], 1)
            self.assertEqual(result["locations"], [dict(position=1, pattern="later_outlier", groups=[1, 2, 1])])
            self.assertEqual(result["comparisons"]["all"]["disagreements"], 2)

    def test_text_and_discrete_outcomes_in_same_plan(self):
        text = "private-response\n" * 120
        rows = self.replies(text, text, text)
        reference = st.analyze(self.plan, rows)
        self.assertEqual(reference["status"], "stable")
        labels = dict(passes=3, probes=[dict(id=self.probe["id"], labels=["a", "b"])])
        decisions = [{"id": self.probe["id"], "pass": i, "label": "a"} for i in (1, 2, 3)]
        self.assertEqual(reference, st.analyze(labels, decisions))
        self.plan["probes"].extend([dict(id="a", candidates=["x", "y"]), dict(id="b", labels=["c", "d"])])
        for i in range(1, 4):
            rows += [{"id": "a", "pass": i, "ranking": ["x", "y"]},
                     {"id": "b", "pass": i, "label": "d" if i == 1 else "c"}]
        result = st.analyze(self.plan, rows, locations=True, change_range=True)
        self.assertEqual((result["patterns"]["stable"], result["patterns"]["first_only"]), (2, 1))
        self.assertEqual(result["locations"][0]["position"], 3)
        self.assertNotIn("private-", json.dumps(result))

    def test_unusable_text_never_supplies_an_answer(self):
        for blank in ("", " \t", "\u3000\n"):
            result = st.analyze(self.plan, self.replies("A", blank), locations=True, change_range=True)
            self.assertEqual(result["status"], "inconclusive")
            self.assertEqual(result["coverage"]["invalid"], 1)
            self.assertEqual(result["coverage"]["missing"], 1)
            self.assertEqual(result["change_range"]["unresolved_probes"], 1)
            self.assertEqual(result["locations"][0]["invalid"], [2])
        rows = self.replies("A", "B") + [{"id": self.probe["id"], "pass": 3, "invalid": True}]
        result = st.analyze(self.plan, rows, change_range=True)
        self.assertEqual((result["exit_code"], result["comparisons"]["all"]["total"]), (2, 0))
        self.assertEqual(result["change_range"]["minimum_changed"], 1)

    def test_invalid_text_and_wrong_protocol(self):
        for bad in (True, False, 0, None, ["a"], {}, "\ud800"):
            with self.assertRaisesRegex(st.InvalidInput, "invalid_text"):
                st.analyze(self.plan, self.replies(bad))
        with self.assertRaisesRegex(st.InvalidInput, "invalid_probe"):
            st._plan(self.plan)
        for probe in (dict(self.probe, labels=["a", "b"]), dict(self.probe, text=1),
                      dict(self.probe, candidates=["a", "b"]), dict(self.probe, text=False)):
            with self.assertRaisesRegex(st.InvalidInput, "invalid_probe"):
                st.analyze(dict(passes=2, probes=[probe]), [])
        for fields in (dict(label="a"), dict(text="abc", invalid=True), dict(text="abc", label="a")):
            with self.assertRaisesRegex(st.InvalidInput, "invalid_observation"):
                st.analyze(self.plan, [{"id": self.probe["id"], "pass": 2, **fields}])

    def test_utf8_and_total_size_bounds_for_iterators(self):
        with patch.multiple(st, _LINE_LIMIT=4, _OBSERVATION_LIMIT=8):
            st.analyze(self.plan, iter(self.replies("🐈", "abcd")))
            for values in (("🐈a",), ("abcde",), ("🐈", "🐈", "a")):
                with self.assertRaisesRegex(st.InvalidInput, "observations_too_large"):
                    st.analyze(self.plan, iter(self.replies(*values)))


class Command(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.plan = Path(folder.name) / "private-plan"
        self.rows = Path(folder.name) / "private-observations"
        self.plan.write_text(json.dumps(PLAN), encoding="utf-8")

    def run_cli(self, expected, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = st.main([str(a) for a in args])
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(code, expected)
        for word in ("private-", "secret", "north", "search", "route"):
            self.assertNotIn(word, out.getvalue())
        return json.loads(out.getvalue())

    def test_saved_text_never_prints_prompts_or_replies(self):
        plan = dict(passes=2, probes=[dict(id="private-key", text=True)])
        self.plan.write_text(json.dumps(plan), encoding="utf-8")
        for value, exit_code in [("secret", 0), ("secret\n", 1), ("", 2), (None, 2)]:
            data = [{"id": "private-key", "pass": 1, "text": "secret"},
                    {"id": "private-key", "pass": 2, "text": value}]
            self.rows.write_text("\n".join(map(json.dumps, data)), encoding="utf-8")
            result = self.run_cli(exit_code, "check", self.plan, self.rows, "--locations", "--change-range")
            if value is None:
                self.assertEqual(result["reasons"], ["invalid_text"])
            elif exit_code == 2:
                self.assertEqual(result["status"], "inconclusive")

    def test_demo_matches_files(self):
        demo = self.run_cli(0, "demo")
        self.assertEqual(demo["source"], "synthetic")
        self.assertEqual((demo["tool_version"], demo["schema_version"]), (st.__version__, 1))
        self.assertEqual((demo["status"], demo["exit_code"]), ("demo", 0))
        result = self.run_cli(1, "check", EXAMPLE / "plan.json", EXAMPLE / "observations.jsonl")
        self.assertEqual(result, demo["report"])
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(result["tool_version"], st.__version__)
        self.assertNotIn("locations", result)

    def test_demo_detects_unexpected_success(self):
        with patch.object(st, "analyze", return_value={"exit_code": 0}):
            self.assertEqual(self.run_cli(2, "demo")["reasons"], ["demo_failed"])

    def test_file_limits_include_line_endings(self):
        first = (json.dumps(ROW) + "\r\n").encode()
        self.rows.write_bytes(first + first.replace(b'"pass": 1', b'"pass": 2'))
        plan_size = self.plan.stat().st_size
        limits = dict(_PLAN_LIMIT=plan_size, _LINE_LIMIT=len(first), _OBSERVATION_LIMIT=2 * len(first))
        with patch.multiple(st, **limits):
            self.run_cli(0, "check", self.plan, self.rows)
        for name, size in limits.items():
            with self.subTest(name=name), patch.object(st, name, size - 1):
                result = self.run_cli(2, "check", self.plan, self.rows)
                expected = "plan_too_large" if name == "_PLAN_LIMIT" else "observations_too_large"
                self.assertEqual(result["reasons"], [expected])

    def test_check_stable_then_empty_file(self):
        self.rows.write_text(json.dumps(ROW) + "\n" + json.dumps({**ROW, "pass": 2}), encoding="utf-8")
        result = self.run_cli(0, "check", self.plan, self.rows)
        self.assertEqual(result["status"], "stable")
        self.rows.write_bytes(b"")
        result = self.run_cli(2, "check", self.plan, self.rows, "--locations")
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["locations"], [dict(position=1, pattern="incomplete",
                                                   missing=[1, 2], invalid=[])])

    def test_optional_range_reveals_no_labels_and_never_hides_gaps(self):
        self.rows.write_text(json.dumps(ROW) + "\n", encoding="utf-8")
        report = self.run_cli(2, "check", self.plan, self.rows, "--locations", "--change-range")
        bounds = report.pop("change_range")
        self.assertEqual((bounds["minimum_changed"], bounds["maximum_changed"]), (0, 1))
        self.assertEqual(report, self.run_cli(2, "check", self.plan, self.rows, "--locations"))
        self.assertNotIn("left", json.dumps(bounds))

    def test_private_data_absent_even_with_locations(self):
        self.rows.write_text(json.dumps(ROW) + "\n" + json.dumps(
            {**ROW, "pass": 2, "ranking": ["right", "left"]}), encoding="utf-8")
        result = self.run_cli(1, "check", self.plan, self.rows, "--locations")
        self.assertEqual(result["locations"], [dict(position=1, pattern="two_pass_change", groups=[1, 2])])
        self.assertNotIn("left", json.dumps(result["locations"]))

    def test_invalid_files_arguments_and_private_data(self):
        for args in ([], ["check", self.plan, self.rows], ["check", self.plan, self.plan.parent],
                     ["demo", "--secret"], ["check", self.plan, self.rows, "--loc"]):
            self.assertEqual(self.run_cli(2, *args)["status"], "invalid_input")
        for data in (b'{"id":"secret","id":"x"}', b'{"id":"secret","pass":1,"pass":2}', b"\xff",
                     b"\n", b"{}{}", b"NaN", b"Infinity", b"-Infinity", b"1.0", b"1e999",
                     b"1" * 20000, b"[" * 5000, b"x" * 262145):
            self.rows.write_bytes(data)
            result = self.run_cli(2, "check", self.plan, self.rows, "--locations")
            self.assertEqual(result["status"], "invalid_input")
            self.assertNotIn("locations", result)
        for data in (b'{"passes":2,"passes":3}', b'{"id":"secret"}', b"\xff"):
            self.plan.write_bytes(data)
            self.assertEqual(self.run_cli(2, "check", self.plan, self.rows)["status"], "invalid_input")


if __name__ == "__main__":
    unittest.main()
