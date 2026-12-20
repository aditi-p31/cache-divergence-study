"""Exercise the example with invented data. Run with python -IB test_job.py."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / "example"


def encode(rows):
    return "".join(json.dumps(r, separators=(",", ":"))+"\n" for r in rows).encode("utf8")


class Trial(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((EXAMPLE/"settings.json").read_bytes())
        self.rows = {name: [json.loads(row) for row in (EXAMPLE/(name+".jsonl")).read_bytes().splitlines()]
                     for name in ("plan", "baseline", "candidate")}
        self.c = self.rows["candidate"]
        self.p = self.rows["plan"]
        self.b = self.rows["baseline"]

    def run_job(self, code, *, freeze=(), locate=False, graded=False, existing=False, raw=None):
        with TemporaryDirectory(prefix="private trial ") as d:
            folder = Path(d)
            args = [sys.executable, "-IB", HERE/"check.py"]
            if graded:
                args.append("--locate-graded" if locate else "--graded")
            elif locate:
                args.append("--locate")
            files = []
            for name, rows in self.rows.items():
                path = folder/(name + ".jsonl")
                data = encode(rows) if not raw or name not in raw else raw[name]
                path.write_bytes(data)
                if name in freeze:
                    self.cfg[name+"_sha256"] = sha256(data).hexdigest()
                files.append(path)
            config, xml = folder/"protected.json", folder/"private.xml"
            config.write_text(json.dumps(self.cfg))
            if existing:
                xml.write_text("untouched")
            r = subprocess.run(args+[config,*files,xml],cwd=d,capture_output=True,timeout=20)
            self.assertEqual(r.stderr, b"")
            result = json.loads(r.stdout)
            self.assertEqual((r.returncode, result["exit_code"]), (code,code),result)
            output = r.stdout + (xml.read_bytes() if xml.exists() else b"")
            for symbol in (b"private trial", b"bin-03", b"UE-12", b"release-15", b"Drill",
                           b"NEVER_LOG", b"fp-release", self.cfg.get("candidate_sha256", "NO_PIN").encode()):
                self.assertNotIn(symbol,output)
            leftovers = set(folder.iterdir()) - {config,*files,xml}
            self.assertFalse(leftovers)
            self.assertEqual("private_plan_lines" in result, locate and code == 1)
            if code != 1 or not locate:
                self.assertNotIn("private_floor_lines", result)
            if existing:
                self.assertEqual(xml.read_text(),"untouched")
            elif code != 2 or xml.exists():
                self.assertNotIn(b"private_",xml.read_bytes())
                self.assertEqual(xml.stat().st_mode & 0o077, 0)
                root = ET.parse(xml).getroot()
                saved = json.loads(root.findtext("./testcase/system-out"))
                for field in ("exit_code", "status", "reasons", "minimum_both", "candidate_both_correct"):
                    self.assertEqual(saved.get(field), result.get(field))
                self.assertEqual((root.attrib["failures"],root.attrib["errors"]),
                                 ("1" if code == 1 else "0", "1" if code in (2,3) else "0"))
            return result

    @staticmethod
    def service_records(build):
        # Synthetic runner plan and independent service fixture, never inferred from an export.
        for case in range(1, 11):
            key = f"bin-{case:02d}"
            for i, arm in enumerate(("A1", "B1", "B2", "A2")):
                seq = 4 * case + i
                yield SimpleNamespace(trial="private-trial", dispatch_number=seq, case_id=key,
                        scheduled_arm=arm, response_id=f"{build}-{key}-{arm}", backend=build,
                        rendered_revision="private-revision", observed_hit=arm.startswith("A"),
                        completed=True, new_execution=True, clock_id=build,
                        started_ns=10 * seq, finished_ns=10 * seq + 9)

    def combined(self, expected, *, graded=False, **override):
        sys.path.insert(0, str(HERE))
        try:
            from check import compare_traced
            settings = dict(trial="private-trial", template="private-revision", queued=True,
                            graded=graded, baseline_build="release-14", candidate_build="release-15",
                            baseline_records=self.service_records("release-14"),
                            candidate_records=self.service_records("release-15"))
            settings.update(override)
            with TemporaryDirectory() as d:
                folder = Path(d)
                files = []
                for name, rows in self.rows.items():
                    data = encode(rows)
                    dest = folder / (name + ".jsonl")
                    dest.write_bytes(data)
                    self.cfg[name + "_sha256"] = sha256(data).hexdigest()
                    files.append(dest)
                cfg, xml = folder / "settings", folder / "result.xml"
                cfg.write_text(json.dumps(self.cfg))
                out, err = StringIO(), StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    rc = compare_traced(cfg, *files, xml, **settings)
                self.assertEqual(err.getvalue(), "")
                result = json.loads(out.getvalue())
                self.assertEqual((rc, result["exit_code"]), (expected, expected))
                self.assertIs(result.get("both_traces_checked"), True if expected != 2 else None)
                self.assertEqual(xml.exists(), expected != 2)
                for marker in ("private-", "release-14", "bin-01", "NEVER_LOG"):
                    self.assertNotIn(marker, out.getvalue())
        finally:
            sys.path.pop(0)

    def test_collector_and_scorer_use_the_same_deliveries(self):
        self.combined(1)
        self.fix()
        self.combined(0)
        self.c[-1]["response"]["id"] = "private-other"
        self.combined(2)

    def test_collector_requires_both_roles_in_graded_mode(self):
        self.graded_inputs()
        self.combined(1, graded=True)
        self.combined(2, graded=True, baseline_records=[])
        self.combined(2, graded=True, candidate_records=self.service_records("release-14"))
        self.combined(2, graded=True, candidate_build="release-14")

    def test_collector_finishes_iterators_before_scoring(self):
        def interrupted():
            yield from self.service_records("release-15")
            raise RuntimeError("NEVER_LOG")
        self.combined(2, candidate_records=interrupted())
        self.combined(2, queued=None)
        self.combined(2, template="different")
        events = list(self.service_records("release-15"))
        events[2].started_ns = events[1].finished_ns
        self.combined(2, candidate_records=events)
        self.combined(2, candidate_records=self.service_records("release-16"),
                      candidate_build="release-16")

    def test_flat_score(self):
        result = self.run_job(1)
        self.assertTrue(result["reported_fingerprints_pinned"])
        self.assertEqual(result["counts"]["candidate_warm_correct"], 9)
        self.assertEqual(result["counts"]["baseline_warm_correct"], 9)
        self.assertEqual(result["counts"]["new_splits"],1)
        self.assertEqual(result["counts"]["questions_to_review"],1)

    def test_locate(self):
        lines = self.run_job(1,locate=True)["private_plan_lines"]
        self.assertEqual(lines,dict(warm_losses=[3],warm_gains=[7],cold_losses=[],cold_gains=[],new_splits=[3]))

    def fix(self):
        for i in (8,11):
            self.c[i]["response"]["choices"][0]["message"]["content"] = "C1"

    def test_fixed(self):
        self.fix()
        self.assertEqual(self.run_job(0,freeze=["candidate"],locate=True)["counts"]["candidate_warm_correct"],10)

    def test_unchanged(self):
        for old, new in zip(self.b,self.c):
            new["response"]["choices"] = old["response"]["choices"]
        self.run_job(0,freeze=["candidate"])

    def test_floor_only(self):
        for old, new in zip(self.b,self.c):
            new["response"]["choices"] = old["response"]["choices"]
        self.cfg["minimum"]=10
        result=self.run_job(1,freeze=["candidate"],locate=True)
        self.assertEqual(result["reasons"], ["candidate_warm_below_min_correct"])
        self.assertFalse(any(result["private_plan_lines"].values()))
        self.assertEqual(result["private_floor_lines"], {"warm": [7]})
        self.run_job(1)

    def graded_inputs(self):
        key = {row["id"]: row.pop("expected") for row in self.p}
        for role in ("baseline", "candidate"):
            del self.cfg[role + "_build"], self.cfg[role + "_fingerprint"]
            for row in self.rows[role]:
                del row["build"]
                text = row["response"]["choices"][0]["message"]["content"]
                row["correct"] = int(text == key[row["id"]])
        for name, rows in self.rows.items():
            self.cfg[name + "_sha256"] = sha256(encode(rows)).hexdigest()

    def test_private_graded_replay(self):
        expected = self.run_job(1, locate=True)["private_plan_lines"]
        self.graded_inputs()
        result = self.run_job(1, graded=True, locate=True)
        self.assertEqual(result["private_plan_lines"], expected)
        self.assertNotIn("reported_fingerprints_pinned", result)
        self.cfg["minimum"] = 10
        self.assertEqual(self.run_job(1, graded=True, locate=True)["private_floor_lines"], {"warm": [3]})

    def test_wrong_format_and_missing_review_controls(self):
        self.run_job(2, graded=True)
        self.graded_inputs()
        self.run_job(2, locate=True)
        for name in list(self.cfg):
            value = self.cfg.pop(name)
            self.run_job(2, graded=True)
            self.cfg[name] = value
        self.cfg["candidate_build"] = "NEVER_LOG"
        self.run_job(2, graded=True)

    def test_private_replay_refuses_changed_bytes(self):
        self.graded_inputs()
        for name, rows in self.rows.items():
            raw = encode(rows).replace(b"\n", b"\r\n")
            result = self.run_job(2, graded=True, raw={name: raw})
            self.assertEqual(result["reasons"], [name + "_changed"])

    def test_no_locations_on_wrong_or_unstable_input(self):
        self.graded_inputs()
        self.run_job(2, graded=True, locate=True, existing=True)
        usage = self.c[-1]["response"]["usage"]
        del usage["prompt_tokens_details"]
        self.run_job(3, graded=True, locate=True, freeze=["candidate"])
        del self.c[-1]["correct"]
        self.run_job(2, graded=True, locate=True, freeze=["candidate"])

    def test_two_path_totals_can_hide_different_misses(self):
        # Keep the baseline warm miss on question 7 and add a cold miss on question 1.
        for i in (1, 2):
            self.b[i]["response"]["choices"][0]["message"]["content"] = "NEVER_LOG"
        for before, after in zip(self.b, self.c):
            after["response"]["choices"] = before["response"]["choices"]
        ordinary = self.run_job(0, freeze=["baseline", "candidate"])
        self.assertNotIn("candidate_both_correct", ordinary)
        self.cfg["minimum_both"] = 9
        for graded in (False, True):
            if graded:
                self.graded_inputs()
            result = self.run_job(1, graded=graded)
            self.assertEqual(result["counts"]["candidate_warm_correct"], 9)
            self.assertEqual(result["counts"]["candidate_cold_correct"], 9)
            self.assertEqual(result["counts"]["questions_to_review"], 0)
            self.assertEqual(result["candidate_both_correct"], 8)
            self.assertEqual(result["reasons"], ["candidate_both_below_minimum"])
            private = self.run_job(1, locate=True, graded=graded)
            self.assertEqual(private["private_floor_lines"], {"both": [1, 7]})
            self.cfg["minimum_both"] = 8
            self.run_job(0, graded=graded)
            self.cfg["minimum_both"] = 9

    def test_joint_floor_never_clears_an_earlier_hold(self):
        self.cfg["minimum_both"] = 9
        self.assertEqual(self.run_job(1)["candidate_both_correct"], 9)
        self.cfg["minimum"] = 10
        self.assertIn("candidate_warm_below_min_correct", self.run_job(1)["reasons"])
        self.cfg["minimum_both"] = 10
        self.assertEqual(self.run_job(1)["reasons"],
                         ["candidate_warm_below_min_correct", "candidate_both_below_minimum"])

    def test_joint_floor_needs_valid_evidence(self):
        self.cfg["minimum_both"] = 9
        del self.c[1]["response"]["usage"]["prompt_tokens_details"]
        self.assertNotIn("candidate_both_correct", self.run_job(2))
        self.assertNotIn("candidate_both_correct", self.run_job(3, freeze=["candidate"]))
        self.run_job(2, existing=True)

    def test_joint_minimum_is_a_count(self):
        for value in (0, -1, 11, True, None, "9", 9.0):
            self.cfg["minimum_both"] = value
            self.assertEqual(self.run_job(2)["reasons"], ["bad_minimum_both"])

    def test_truncation_is_not_success(self):
        self.fix()
        for i in (8,11):
            self.c[i]["response"]["choices"][0]["finish_reason"]="length"
        result=self.run_job(1,freeze=["candidate"], locate=True)
        self.assertEqual(result["private_plan_lines"]["warm_losses"],[3])

    def test_whitespace_is_significant(self):
        for i in (8,11):
            self.c[i]["response"]["choices"][0]["message"]["content"]="C1 "
        self.run_job(1,freeze=["candidate"])

    def test_control_changed(self):
        for i in (0,3):
            self.c[i]["response"]["usage"]["prompt_tokens_details"]["cached_tokens"]=111
        self.run_job(3,freeze=["candidate"])

    def test_missing_telemetry(self):
        del self.c[0]["response"]["usage"]["prompt_tokens_details"]
        self.run_job(3,freeze=["candidate"],locate=True)

    def test_measured_zeros_are_not_warm(self):
        for r in self.c:
            r["response"]["usage"]["prompt_tokens_details"]["cached_tokens"]=0
        self.run_job(3,freeze=["candidate"])

    def test_false_cold_control(self):
        self.c[1]["response"]["usage"]["prompt_tokens_details"]["cached_tokens"]=1
        self.run_job(3,freeze=["candidate"])

    def test_repeat_disagrees(self):
        self.c[0]["response"]["choices"][0]["message"]["content"]="NEVER_LOG"
        self.run_job(3,freeze=["candidate"],locate=True)

    def test_missing_request(self):
        self.c.pop()
        self.run_job(2,freeze=["candidate"])

    def test_duplicate_response(self):
        self.c[-1]["response"]["id"]=self.b[0]["response"]["id"]
        self.run_job(2,freeze=["candidate"],locate=True)

    def test_injected_grade(self):
        self.c[8]["correct"]=True
        self.run_job(2,freeze=["candidate"])

    def test_changed_key(self):
        self.p[2]["expected"]="D1"
        self.assertEqual(self.run_job(2)["reasons"],["plan_changed"])

    def test_missing_key(self):
        self.p[2]["expected"]=""
        self.run_job(2,freeze=["plan"])

    def test_changed_request(self):
        self.c[0]["request"]["messages"][-1]["content"]="NEVER_LOG"
        self.run_job(2,freeze=["candidate"])

    def test_reordered(self):
        self.c[1],self.c[2]=self.c[2],self.c[1]
        self.run_job(2,freeze=["candidate"])

    def test_stale_reference(self):
        self.b[0]["response"]["id"]="another-request"
        self.assertEqual(self.run_job(2)["reasons"],["baseline_changed"])

    def test_changed_candidate(self):
        self.fix()
        self.assertEqual(self.run_job(2)["reasons"],["candidate_changed"])

    def test_same_build(self):
        self.cfg["candidate_build"]=self.cfg["baseline_build"]
        self.run_job(2)

    def test_swapped_builds(self):
        self.rows["candidate"],self.rows["baseline"]=self.b,self.c
        self.run_job(2,freeze=["candidate","baseline"])

    def test_stale_build_label(self):
        self.c[0]["build"]="NEVER_LOG"
        self.run_job(2,freeze=["candidate"])

    def test_model_mismatch(self):
        self.c[0]["response"]["model"]="wrong"
        self.run_job(2,freeze=["candidate"])

    def test_fingerprint_change(self):
        self.c[0]["response"]["system_fingerprint"]="wrong"
        self.run_job(2,freeze=["candidate"])

    def test_whole_candidate_routed_to_old_build(self):
        self.fix()
        for row in self.c:
            row["response"]["system_fingerprint"] = self.cfg["baseline_fingerprint"]
        result = self.run_job(2, freeze=["candidate"], locate=True)
        self.assertEqual(result["reasons"], ["candidate_fingerprint_mismatch"])

    def test_whole_baseline_routed_elsewhere(self):
        for row in self.b:
            row["response"]["system_fingerprint"] = "NEVER_LOG"
        result = self.run_job(2, freeze=["baseline"])
        self.assertEqual(result["reasons"], ["baseline_fingerprint_mismatch"])

    def test_pinned_reply_missing_fingerprint(self):
        del self.c[-1]["response"]["system_fingerprint"]
        self.assertEqual(self.run_job(2, freeze=["candidate"])["reasons"],
                         ["candidate_fingerprint_mismatch"])

    def test_no_fingerprints_when_pinned(self):
        for row in self.b + self.c:
            row["response"]["system_fingerprint"] = None
        self.run_job(2, freeze=["baseline", "candidate"])

    def test_pins_must_be_distinct(self):
        self.cfg["candidate_fingerprint"] = self.cfg["baseline_fingerprint"]
        self.assertEqual(self.run_job(2)["reasons"], ["indistinguishable_fingerprint_pins"])

    def test_no_single_pin(self):
        for field in ("baseline_fingerprint", "candidate_fingerprint"):
            old = self.cfg.pop(field)
            self.assertEqual(self.run_job(2)["reasons"], ["bad_settings"])
            self.cfg[field] = old

    def test_invalid_pin(self):
        for bad in (None, True, {}, "", " NEVER_LOG", "NEVER_LOG\n"):
            self.cfg["candidate_fingerprint"] = bad
            self.assertEqual(self.run_job(2)["reasons"], ["invalid_fingerprint_pin"])

    def test_old_settings_without_pins(self):
        del self.cfg["baseline_fingerprint"], self.cfg["candidate_fingerprint"]
        self.assertFalse(self.run_job(1)["reported_fingerprints_pinned"])
        for row in self.b + self.c:
            del row["response"]["system_fingerprint"]
        result = self.run_job(1, freeze=["baseline", "candidate"])
        self.assertFalse(result["reported_fingerprints_pinned"])

    def test_unpinned_mixed_routes_are_still_invalid(self):
        del self.cfg["baseline_fingerprint"], self.cfg["candidate_fingerprint"]
        self.c[-1]["response"]["system_fingerprint"] = "NEVER_LOG"
        self.assertEqual(self.run_job(2, freeze=["candidate"])["reasons"],
                         ["inconsistent_fingerprint"])

    def test_unknown_case(self):
        self.c[0]["id"]="NEVER_LOG"
        self.run_job(2,freeze=["candidate"])

    def test_exclusive_creation(self):
        self.run_job(2,existing=True)

    def test_invalid_settings(self):
        self.cfg["minimum"]=True
        self.run_job(2)

    def test_unreadable_raw(self):
        self.run_job(2,raw={"candidate":b"{NEVER_LOG}"},freeze=["candidate"])

    def test_duplicate_fields(self):
        self.run_job(2,raw={"plan":b'{"id":1,"id":"NEVER_LOG"}'},freeze=["plan"])


if __name__ == "__main__":
    unittest.main()
