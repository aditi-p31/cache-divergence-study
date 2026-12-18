"""Generate matched inputs using the real CLI path, including its privacy settings."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cachecheck
import compare


@unittest.skipUnless(hasattr(os, "fchmod"), "producing private manifests requires POSIX")
class TestCompare(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.a = self.make("baseline", {0})
        self.b = self.make("candidate", {1})

    def make(self, name, different, build="b123", extra=()):
        calls = iter(range(12))

        def reply(url, body, *args):
            if body is None:
                return {"total_slots": 1, "build_info": build}
            i = next(calls)
            hit = i % 6 in (1, 3)
            first = i % 6 in (0, 2)
            return {"choices": [{"message": {"content": "private" + str(hit and i // 6 in different)},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12 if first else 40, "completion_tokens": 8,
                              "prompt_tokens_details": {"cached_tokens": 19 if hit else 0}}}

        data, meta = (self.path / (name + suffix) for suffix in (".json", ".private"))
        with patch.object(cachecheck, "http_json", reply), contextlib.redirect_stdout(io.StringIO()):
            cachecheck.main(["--share-only", "--n", "2", "--out", str(data), "--private-manifest", str(meta),
                             "--environment-id", "private-machine", "--model-sha256", "d" * 64,
                             "--base-url", "http://private", *extra])
        return data, meta

    def invoke(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = compare.main([str(x) for x in args])
        self.assertNotIn("private", out.getvalue() + err.getvalue())
        self.assertNotIn("d" * 64, out.getvalue())
        return code, json.loads(out.getvalue())

    def test_equal_counts_can_hide_a_new_divergence(self):
        code, result = self.invoke(*self.a, *self.b)
        self.assertEqual(code, 1)
        self.assertEqual(result["baseline_diverged"], result["candidate_diverged"])
        self.assertEqual((result["newly_divergent"], result["no_longer_divergent"]), (1, 1))
        self.assertFalse(result["task_scores_evaluated"])

    def test_stable_and_removed(self):
        for name, different in (("repeat", {0}), ("clean", set())):
            code, result = self.invoke(*self.a, *self.make(name, different))
            self.assertEqual(code, 0)
            self.assertEqual(result["divergent_both"], len(different))

    def test_duplicate_and_engine(self):
        self.assertEqual(self.invoke(*self.a, *self.a)[1]["reason"], "same_run")
        upgrade = self.make("next", {1}, "b124")
        self.assertEqual(self.invoke(*self.a, *upgrade)[1]["reason"], "engine_mismatch")
        code, result = self.invoke(*self.a, *upgrade, "--allow-engine-change")
        self.assertEqual((code, result["engine_changed"]), (1, True))

    def test_skipped_and_settings(self):
        skipped = self.make("skip", set(), extra=["--skip-hit-check"])
        self.assertEqual(self.invoke(*self.a, *skipped)[1]["reason"], "unverified_run")
        other = self.make("config", set(), extra=["--seed", "123"])
        self.assertEqual(self.invoke(*self.a, *other)[1]["reason"], "settings_mismatch")

    def test_invalid_arguments_and_files(self):
        for args in (["private"], [*self.a, *self.b, "--private"],
                     [*self.a, self.path / "private", self.b[1]]):
            self.assertEqual(self.invoke(*args)[0], 2)
        self.b[0].write_bytes(self.b[0].read_bytes() + b" ")
        self.assertEqual(self.invoke(*self.a, *self.b)[1]["reason"], "report_digest_mismatch")

    def test_malformed_manifest_never_prints_a_traceback(self):
        for raw in ("null", "[]", "1", '{"a":null,"a":1}', '"private"'):
            self.b[1].write_text(raw)
            self.assertEqual(self.invoke(*self.a, *self.b)[0], 2)

    def test_vector_cannot_be_edited_silently(self):
        m = json.loads(self.b[1].read_bytes())
        m["probe_results"].reverse()
        self.b[1].write_text(json.dumps(m))
        self.assertEqual(self.invoke(*self.a, *self.b)[1]["reason"], "manifest_digest_mismatch")

    def test_unmatched_evidence_rejected_even_with_current_hashes(self):
        base = json.loads(self.b[1].read_bytes())
        for key, value, reason in (("environment_id_supplied", None, "environment_label_required"),
                                   ("environment_id_supplied", "other", "environment_mismatch"),
                                   ("model_sha256_supplied", "0" * 64, "model_mismatch"),
                                   ("workload_sha256", "0" * 64, "workload_mismatch"),
                                   ("tool_source_sha256", "0" * 64, "tool_mismatch"),
                                   ("probe_results", ["same", "same"], "probe_counts_mismatch")):
            m = dict(base)
            m.pop("manifest_sha256")
            m[key] = value
            m["manifest_sha256"] = cachecheck.manifest_digest(m)
            self.b[1].write_text(json.dumps(m))
            code, result = self.invoke(*self.a, *self.b, "--allow-engine-change")
            self.assertEqual((code, result["reason"]), (2, reason))

    def test_partial_run_rejected(self):
        r, m = (json.loads(f.read_bytes()) for f in self.b)
        r["summary"]["probes_verified"] = 1
        self.b[0].write_text(json.dumps(r))
        m.pop("manifest_sha256")
        m["summary_sha256"] = hashlib.sha256(self.b[0].read_bytes()).hexdigest()
        m["manifest_sha256"] = cachecheck.manifest_digest(m)
        self.b[1].write_text(json.dumps(m))
        self.assertEqual(self.invoke(*self.a, *self.b)[1]["reason"], "full_verified_coverage_required")
