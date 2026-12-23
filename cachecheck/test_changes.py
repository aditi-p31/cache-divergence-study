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
        self.assertIn("Without the cache, 1 of 5 answers are not the same", out)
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
