"""Exercise single-build conversion and agreement with the installed CLIs."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent


class ConvertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="chat test ")
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name) / "private"
        result = subprocess.run([sys.executable, "-IB", str(ROOT / "demo.py"),
                                 "--keep", str(cls.folder)], check=True, capture_output=True)
        assert json.loads(result.stdout)["self_test"] == "passed"
        cls.digest = (cls.folder / "cases.sha256").read_text().strip()
        cls.data = (cls.folder / "cases.jsonl").read_bytes()
        cases = [json.loads(row) for row in cls.data.splitlines()]
        cls.plan = hashlib.sha256("\n".join(
            hashlib.sha256(c["question"].encode()).hexdigest() for c in cases).encode()).hexdigest()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="conversion ")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cases = self.tmp / "case list"
        self.cases.write_bytes(self.data)
        self.out = self.tmp / "build.csv"

    def convert(self, name, code, *, digest=None, extra=()):
        p = subprocess.run([sys.executable, "-IB", ROOT / "recorded_chat.py", "convert",
                            self.cases, self.folder / (name + ".jsonl"), "--expected", "3",
                            "--cases-sha256", digest or self.digest, "--out", self.out, *extra],
                           cwd=self.tmp, capture_output=True, timeout=30)
        self.assertEqual((p.returncode, p.stderr), (code, b""))
        report = json.loads(p.stdout)
        self.assertEqual(report["exit_code"], code)
        for token in (b"DISPATCH", b"invoice", b"example-router", self.digest.encode(),
                      str(self.tmp).encode(), self.plan.encode()):
            self.assertNotIn(token, p.stdout)
        return report

    def cli(self, name, *args):
        path = Path(sys.executable).parent / (name + (".exe" if os.name == "nt" else ""))
        p = subprocess.run([path, *args], capture_output=True, cwd=self.tmp, timeout=30)
        self.assertEqual(p.stderr, b"")
        data = json.loads(p.stdout)
        self.assertEqual(data["exit_code"], p.returncode)
        return data

    def test_csv_matches_published_evaluator_and_gate(self):
        for name in ("baseline", "clean", "regression", "incomplete"):
            self.out = self.tmp / (name + ".csv")
            result = self.convert(name, 3 if name == "incomplete" else 1)
            self.assertEqual(result, self.cli("llm-cachecheck-eval", self.out, "--expected", "3",
                                             "--min-hit-percent", "100", "--plan-sha256", self.plan))
            if name != "baseline":
                gate = self.cli("llm-cachecheck-score-gate", self.tmp / "baseline.csv", self.out,
                                "--expected", "3", "--plan-sha256", self.plan, "--min-correct", "2")
                xml = ElementTree.parse(self.folder / (name + ".xml"))
                self.assertEqual(gate, json.loads(xml.findtext("testcase/system-out")))

    def test_missing_zero_stays_blank_and_inconclusive(self):
        report = self.convert("incomplete", 3)
        self.assertEqual(report["counts"]["missing_telemetry"], 1)
        with self.out.open(newline="") as stream:
            table = list(csv.DictReader(stream))
        self.assertEqual(len(table), 3)
        self.assertEqual(table[0]["B1_cached_tokens"], "")
        self.assertEqual(table[0]["B2_cached_tokens"], "0")

    def test_no_raw_fields_and_private_output(self):
        self.convert("baseline", 1)
        if os.name == "posix":
            self.assertEqual(self.out.stat().st_mode & 0o077, 0)
        self.assertNotIn(b"DISPATCH", self.out.read_bytes())
        self.assertNotIn(b"invoice", self.out.read_bytes())
        self.assertNotIn(b"example-router", self.out.read_bytes())

    def test_invalid_input_writes_nothing(self):
        self.convert("invalid", 2)
        self.assertFalse(self.out.exists())

    def test_protects_existing_file(self):
        self.out.write_bytes(b"earlier result")
        self.convert("clean", 2)
        self.assertEqual(self.out.read_bytes(), b"earlier result")

    def test_ambiguous_duplicate_flag(self):
        self.convert("clean", 2, extra=("--expected=4",))
        self.assertFalse(self.out.exists())

    def test_replaced_controls(self):
        self.cases.write_bytes(self.data.replace(b"invoice-fr", b"changed"))
        self.assertEqual(self.convert("clean", 2)["reasons"], ["case_file_changed"])
        self.assertFalse(self.out.exists())

    def test_invalid_json_input(self):
        for data in (self.data.replace(b'{"id":', b'{"id":"duplicate","id":', 1),
                     self.data.replace(b'"temperature":0', b'"temperature":NaN', 1),
                     b'\xff\xfe', self.data + b'\n'):
            with self.subTest(n=len(data)):
                self.cases.write_bytes(data)
                self.convert("clean", 2, digest=hashlib.sha256(data).hexdigest())
                self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
