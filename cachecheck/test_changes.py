"""Two full reports: before and after an upgrade, and a list of known differences."""
import copy
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

try:
    from . import cachecheck, compare
    from .test_cachecheck import FakeServer
except ImportError:
    import cachecheck
    import compare
    from test_cachecheck import FakeServer


def row(n, differs=False, valid=True, cold="cold", cached=9, second=None):
    reply = {"content": cold, "cached_tokens": 0}
    out = {"probe": n, "valid": valid, "paths_differ": differs, "recompute_path": [reply, reply],
           "cache_path": [{"content": "warm" if differs else cold, "cached_tokens": cached}] * 2}
    if second:
        out["second_test"] = {"status": second}
    return out


def report(*rows, **more):
    return dict({"tool": "llm-cachecheck 0.11.0", "mode": "llamacpp", "max_tokens": 256, "seed": 42,
                 "probe_file_sha256": None, "probes": list(rows),
                 "summary": {"probes_planned": len(rows), "probes_valid": sum(r["valid"] for r in rows)}}, **more)


class ChangesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def save(self, name, data):
        path = os.path.join(self.folder, name)
        with open(path, "w") as fh:
            fh.write(data if isinstance(data, str) else json.dumps(data))
        return path

    def compare(self, old, new, *more):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = compare.main([self.save("a.json", old), self.save("b.json", new)] + list(more))
        return code, out.getvalue(), err.getvalue()

    def test_new_known_and_gone(self):
        old = report(row(1, True), row(2, True), row(3), row(4), row(5), row(6, valid=False))
        new = report(row(1, True), row(2), row(3, True), row(4, cold="other"), row(5), row(6, True))
        code, out, _ = self.compare(old, new, "--json")
        result = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual([result[k] for k in ("new", "known", "gone", "no_result", "answer_without_cache_moved")],
                         [[3, 6], [1], [2], [], [4]])
        code, out, _ = self.compare(old, new)
        self.assertIn("new differences          2   (probes 3, 6)", out)
        self.assertIn("Recompute path: 1 of 5 answers are not the same", out)
        self.assertNotIn("other", out)
        code, out, _ = self.compare(new, new)
        self.assertEqual(code, 0)
        self.assertIn("No new difference.", out)
        self.assertIn("0 of 6 answers are not the same as in the earlier report.\n", out)

    def test_runs_without_a_verdict(self):
        good = report(*[row(n) for n in range(1, 6)])
        poor = report(row(1), row(2), row(3), row(4, valid=False), row(5, True, cached=0))
        code, out, _ = self.compare(good, poor)
        self.assertEqual(code, 2)
        self.assertIn("no result now            2   (probes 4, 5)", out)
        for bad, words in ((report(*good["probes"], seed=1), "another --seed"),
                           (report(*good["probes"], max_tokens=1), "another --max-tokens"),
                           (report(*good["probes"], temperature=0.7), "another --temperature"),
                           (report(*good["probes"], probe_file_sha256="ab"), "another --probes file"),
                           (report(*good["probes"], endpoint="completions"), "another --completions"),
                           (report(*good["probes"][:3]), "only 3 of the 5"),
                           (report(row(1, valid=False)), "no conversation with a result"),
                           ({"tool": "llm-cachecheck-repeat 1", "probes": []}, "not a full report"),
                           ("[]", "not a full report"), ("{", "not a full report")):
            code, out, err = self.compare(bad, good)
            self.assertEqual((code, out), (2, ""), words)
            self.assertIn(words, err)
        changed = copy.deepcopy(good)
        changed["summary"]["serving_identity_changed"] = True
        self.assertIn("changed during the run", self.compare(good, changed)[2])

    def test_a_local_difference_counts_only_if_it_came_back(self):
        old = report(row(1), row(2), confirm=True, command="llm-cachecheck-local", runtime="ollama")
        new = report(row(1, True, second="confirmed"), row(2, True, second="no_difference"),
                     confirm=True, command="llm-cachecheck-local", runtime="ollama")
        result = json.loads(self.compare(old, new, "--json")[1])
        self.assertEqual((result["new"], result["no_result"]), ([1], [2]))

    def sample(self, n=1, first="start", warm="warm", cold="cold", finish="stop"):
        item = row(n, warm != cold, cold=cold)
        item["cache_path"][0]["content"] = warm
        item["turn1"] = [{"content": first, "cached_tokens": 0} for _ in range(2)]
        for path in ("turn1", "cache_path", "recompute_path"):
            for reply in item[path]:
                reply["finish_reason"] = finish
        return item

    def test_distinguish_first_answer_from_followup_changes(self):
        old = report(*(self.sample(n) for n in range(1, 7)))
        new = report(self.sample(1, cold="warm"), self.sample(2, warm="cold"),
                     self.sample(3, cold="other", warm="other"),
                     self.sample(4, first="private", cold="warm"),
                     self.sample(5, finish="length", cold="warm"), row(6))
        code, text, err = self.compare(old, new, "--json")
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn("private", text)
        result = json.loads(text)
        self.assertEqual(result["gone"], [1, 2, 3, 4, 5, 6])
        pairs = result["paired_text"]
        self.assertEqual([pairs[k] for k in ("first_same", "first_changed", "first_unknown")], [4, 1, 1])
        self.assertEqual(pairs["same_first"], {"pairs": 4, "cache_path_changed": 2, "recompute_path_changed": 3,
                                              "both_changed": 1, "new": 0, "gone": 4, "known": 0})
        self.assertEqual(pairs["same_first_all_stop"], {"pairs": 3, "cache_path_changed": 2,
                                                       "recompute_path_changed": 2, "both_changed": 1,
                                                       "new": 0, "gone": 3, "known": 0})
        _, out, _ = self.compare(old, new)
        self.assertIn("First reply text: 4 unchanged, 1 changed, 1 unavailable", out)
        self.assertNotIn("private", out)
        self.assertNotIn("The new setup changed", out)
        self.assertEqual(json.loads(self.compare(new, old, "--json")[1])["paired_text"]["same_first"]["new"], 4)

    def test_same_first_requires_two_results_and_all_stop_needs_all_repeats(self):
        a, b = self.sample(1), self.sample(2)
        del a["cache_path"][0]["finish_reason"]
        b["valid"] = False
        old = report(a, b)
        new = report(self.sample(1), self.sample(2))
        summary = json.loads(self.compare(old, new, "--json")[1])
        self.assertEqual(summary["new"], [2])
        self.assertEqual(summary["paired_text"]["first_same"], 1)
        self.assertEqual(summary["paired_text"]["same_first"]["known"], 1)
        self.assertEqual(summary["paired_text"]["same_first_all_stop"]["pairs"], 0)

    def test_first_reply_content_only_and_unknown_counts(self):
        a, b = self.sample(1), self.sample(1)
        for reply in b["turn1"]:
            reply["reasoning"] = "sensitive thinking"
        for item in (a, b):
            for reply in item["cache_path"]:
                reply["cached_tokens"] = None
        _, text, _ = self.compare(report(a), report(b), "--json")
        self.assertNotIn("sensitive", text)
        self.assertEqual(json.loads(text)["paired_text"]["first_same"], 1)

    def test_hash_only_inputs_preserve_gate_without_inventing_text_counts(self):
        item = self.sample()
        for path in ("turn1", "cache_path", "recompute_path"):
            for reply in item[path]:
                reply.pop("content", None)
                reply["answer_sha256"] = {"turn1": "0", "cache_path": "1", "recompute_path": "2"}[path] * 64
        item["second_test"] = None
        hidden = report(item, command="llm-cachecheck-local")
        full = report(self.sample(), command="llm-cachecheck-local")
        full["probes"][0]["second_test"] = None
        for old in (hidden, full):
            code, text, _ = self.compare(old, hidden, "--json")
            self.assertEqual(code, 0)
            self.assertNotIn("11111111", text)
            data = json.loads(text)
            self.assertEqual(data["known"], [1])
            self.assertEqual(data["answers_compared"], 0)
            self.assertEqual(data["paired_text"]["first_unknown"], 1)
            self.assertEqual(data["paired_text"]["same_first"]["pairs"], 0)

    def test_invalid_counts_and_ids_cannot_pass(self):
        good = report(row(1), row(2))
        for field, values in (("probes_planned", (0, -1, 1, None, 2.0, "2", True)),
                              ("probes_valid", (1, 3, None, 2.0, "2", True))):
            for value in values:
                bad = copy.deepcopy(good)
                bad["summary"][field] = value
                self.assertEqual(self.compare(good, bad)[:2], (2, ""), (field, value))
        for field, values in (("probe", (0, -1, 2, 3, True, "1", 1.5)),
                              ("valid", (1, "false")), ("paths_differ", ("False", 0, None))):
            for value in values:
                bad = copy.deepcopy(good)
                bad["probes"][0][field] = value
                self.assertEqual(self.compare(bad, good)[:2], (2, ""), (field, value))

    def test_unusable_paths_get_no_verdict(self):
        good = report(self.sample())
        for key in ("recompute_path", "cache_path", "turn1"):
            for value in (None, [], [None], [{}], "path", {}, [{"content": 3, "cached_tokens": 3}]):
                bad = copy.deepcopy(good)
                bad["probes"][0][key] = value
                code, text, err = self.compare(good, bad)
                self.assertEqual((code, text), (2, ""), (key, value))
                self.assertNotIn("Traceback", err)
            bad = copy.deepcopy(good)
            del bad["probes"][0][key]
            self.assertEqual(self.compare(good, bad)[0], 0 if key == "turn1" else 2)

    def test_ambiguous_json_or_invalid_metadata_get_no_verdict(self):
        good = report(row(1))
        for bad in (json.dumps(good).replace('"valid": true', '"valid": false, "valid": true'),
                    report(row(1), settings=["sensitive"]), report(row(1), seed=float("nan")),
                    report(row(1), confirm="false")):
            code, out, err = self.compare(good, bad)
            self.assertEqual((code, out), (2, ""))
            self.assertIn("No verdict", err)
            self.assertNotIn("sensitive", err)

    def test_failed_requests_keep_their_place(self):
        old = report(*[row(n) for n in range(1, 6)])
        new = report(*[row(n) for n in (1, 2, 4, 5)])
        new["summary"].update(probes_planned=5, probes_failed=1)
        code, text, err = self.compare(old, new, "--json")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(text)["no_result"], [3])
        self.assertEqual(json.loads(text)["paired_text"]["first_unknown"], 4)

    def test_missing_hit_or_invalid_cache_values(self):
        old = report(row(1))
        for cached in (False, -4, 2.0, "8"):
            self.assertEqual(self.compare(old, report(row(1, cached=cached)))[0], 2)
        self.assertEqual(self.compare(old, report(row(1, cached=None)))[0], 0)
        self.assertEqual(self.compare(old, report(row(1, cached=0)))[0], 2)


    def test_explicit_inconclusive_local_run_cannot_pass_on_coverage(self):
        complete = report(*[row(n) for n in range(1, 6)], command="llm-cachecheck-local")
        stopped = report(*complete["probes"][:4], command="llm-cachecheck-local",
                         outcome="inconclusive", exit_code=2, verdict="no_verdict_stopped_by_user")
        stopped["summary"].update(probes_planned=5, probes_failed=0, probes_not_run=1)
        for old, new in ((complete, stopped), (stopped, complete)):
            code, out, err = self.compare(old, new)
            self.assertEqual((code, err), (2, ""))
            self.assertIn("explicitly records no verdict", out)
            data = json.loads(self.compare(old, new, "--json")[1])
            self.assertEqual((data["exit_code"], data["status"]), (2, "inconclusive"))
            self.assertTrue(data["source_inconclusive"])

    def test_contradictory_answers_cannot_pass(self):
        good = report(self.sample())
        for key in ("turn1", "cache_path", "recompute_path"):
            bad = copy.deepcopy(good)
            pair = bad["probes"][0][key]
            pair[1] = dict(pair[1], content="different reply")
            self.assertEqual(self.compare(good, bad)[0], 2)
        bad = copy.deepcopy(good)
        bad["probes"][0]["paths_differ"] = False
        self.assertEqual(self.compare(good, bad)[0], 2)
        bad = copy.deepcopy(good)
        bad["probes"][0]["recompute_path"][0]["cached_tokens"] = 7
        self.assertEqual(self.compare(good, bad)[0], 2)

    def test_reasoning_only_difference_counts_in_gate_but_visible_text_is_unchanged(self):
        a = self.sample(warm="cold")
        b = copy.deepcopy(a)
        b["paths_differ"] = True
        for reply in b["cache_path"]:
            reply["reasoning"] = "private reasoning"
        code, text, _ = self.compare(report(a), report(b), "--json")
        self.assertEqual(code, 1)
        self.assertNotIn("private", text)
        pair = json.loads(text)["paired_text"]["same_first"]
        self.assertEqual((pair["new"], pair["cache_path_changed"], pair["recompute_path_changed"]), (1, 0, 0))

    def test_the_gate(self):
        calm, moved = FakeServer(), FakeServer(diverge=True)
        self.addCleanup(calm.close)
        self.addCleanup(moved.close)

        def run(server, out, *more):
            text, err = io.StringIO(), io.StringIO()
            with redirect_stdout(text), redirect_stderr(err):
                try:
                    code = cachecheck.main(["--base-url", server.url, "--n", "3", "--out",
                                            os.path.join(self.folder, out)] + list(more))
                except SystemExit as stop:
                    code = stop.code
            return code, text.getvalue() + err.getvalue()

        first, second = (os.path.join(self.folder, n) for n in ("calm.json", "moved.json"))
        self.assertEqual(run(calm, "calm.json")[0], 0)
        code, text = run(moved, "moved.json", "--baseline", first)
        self.assertEqual(code, 1)
        self.assertIn("new differences          3", text)
        code, text = run(moved, "again.json", "--baseline", second)
        self.assertEqual(code, 0)
        self.assertIn("known differences        3", text)
        code, text = run(calm, "x.json", "--baseline", second, "--seed", "7")
        self.assertEqual(code, 2)
        self.assertIn("another --seed", text)
        calls = len(calm.calls) if hasattr(calm, "calls") else 0
        for bad in (["--baseline", self.save("no.json", "{}")], ["--baseline", os.path.join(self.folder, "none")]):
            self.assertEqual(run(calm, "y.json", *bad)[0], 2)
        self.assertEqual(run(calm, "calm.json", "--baseline", first)[0], 2)
        self.assertEqual(run(calm, "z.json", "--share-only", "--baseline", first)[0], 2)
        self.assertEqual(len(calm.calls) if hasattr(calm, "calls") else 0, calls)


if __name__ == "__main__":
    unittest.main()
