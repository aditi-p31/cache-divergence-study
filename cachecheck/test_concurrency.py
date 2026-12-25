"""Independent scheduler fixtures for the offline concurrency CLI."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import concurrency


PRIVATE = "private-schedule"


def digest(s):
    return sha256(s.encode()).hexdigest()


def plan():
    return dict(schema_version=1, settings_sha256=digest("fixed build and decoding"),
                requests=[dict(request_sha256=digest("first"), prompt_tokens=4, cached_tokens=0),
                          dict(request_sha256=digest("second"), prompt_tokens=5, cached_tokens=2)])


def launch(number, mode, *, changed=False, split=()):
    """Two prefill chunks and two decode steps produce three sampled tokens."""
    job = plan()
    tag = f"{PRIVATE}-{number}"
    attempts, events = [], []
    for i, request in enumerate(job["requests"]):
        answer = "other" if changed and i == 0 else f"answer-{i}"
        attempts.append(dict(attempt_id=f"{tag}-{i}", request_sha256=request["request_sha256"],
                             output_sha256=digest(answer), status="ok", output_tokens=3))

    def emit(kind, **fields):
        seq = len(events) + 1
        # Each launch uses a different clock origin and interval.
        events.append(dict(seq=seq, t_ns=number * 1000 + seq * (number + 1), kind=kind, **fields))

    groups = ((0,), (1,)) if mode == "serial" else ((0, 1),)
    for group in groups:
        for i in group:
            emit("start", attempt_id=attempts[i]["attempt_id"], **job["requests"][i])
        for step, counts in enumerate(((1, 1), (3, 2), (1, 1), (1, 1))):
            members = [dict(attempt_id=attempts[i]["attempt_id"], tokens=counts[i]) for i in group]
            if step in split:
                for member in members:
                    emit("batch", members=[member])
            else:
                emit("batch", members=members)
        for i in reversed(group):
            emit("finish", attempt_id=attempts[i]["attempt_id"],
                 output_sha256=attempts[i]["output_sha256"])
    return dict(schema_version=1, launch_id=tag, mode=mode, settings_sha256=job["settings_sha256"],
                attempts=attempts, events=events)


def partition(record, *, shared):
    """Split a logical batch into explicit internal groups, including prompt chunks."""
    for event in record["events"]:
        if event["kind"] != "batch":
            continue
        members = deepcopy(event["members"])
        groups = []
        if members[0]["tokens"] > 1:
            groups.append([dict(members[0], tokens=1)])
            members[0]["tokens"] -= 1
        groups.extend([members] if shared else [[m] for m in members])
        event["microbatches"] = groups
    return record


class Concurrency(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix=PRIVATE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = self.save("plan", plan())
        self.pin = ("--plan-sha256", sha256(self.job.read_bytes()).hexdigest())
        self.s1, self.c1, self.c2, self.s2 = (
            self.save(str(i), launch(i, mode))
            for i, mode in enumerate(("serial", "concurrent", "concurrent", "serial")))
        self.args = ("check", self.job, self.s1, self.c1, self.c2, self.s2)

    def save(self, name, record):
        path = self.root / name
        path.write_bytes(json.dumps(record).encode() + b"\n")
        return path

    def cli(self, code, *args, process=False):
        args = list(map(str, args))
        if process:
            p = subprocess.run([sys.executable, "-BS", str(Path(concurrency.__file__).resolve()), *args],
                               cwd=self.root, capture_output=True, text=True, timeout=30)
            rc, stdout, stderr = p.returncode, p.stdout, p.stderr
        else:
            out, err = StringIO(), StringIO()
            with patch("socket.socket", side_effect=AssertionError("unexpected network")), \
                    redirect_stdout(out), redirect_stderr(err):
                rc = concurrency.main(args)
            stdout, stderr = out.getvalue(), err.getvalue()
        self.assertEqual(stderr, "")
        self.assertNotIn(PRIVATE, stdout)
        self.assertNotRegex(stdout, r"[a-fA-F0-9]{64}")
        report = json.loads(stdout)
        self.assertEqual((rc, report["exit_code"]), (code, code), report)
        if code == 2:
            self.assertEqual(report["status"], "inconclusive")
            self.assertTrue(report["reason"])
        return report

    def test_agreement_with_reversed_completion_and_different_clocks(self):
        before = {p: p.read_bytes() for p in self.root.iterdir()}
        self.cli(0, "demo")
        self.cli(0, "validate", self.job, *self.pin)
        self.cli(0, "validate", self.job, self.c1, *self.pin)
        report = self.cli(0, *self.args, *self.pin, process=True)
        self.assertEqual((report["status"], report["changed_requests"]), ("agreement", 0))
        self.assertEqual([r["shared_batches"] for r in report["launches"]], [0, 4, 4, 0])
        self.assertEqual([r["shared_microbatches"] for r in report["launches"]], [None] * 4)
        self.assertIn("microbatches_unreported", report["warnings"])
        self.assertEqual([r["overlap_ns"] for r in report["launches"]], [0, 10, 15, 0])
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})

    def test_stable_difference_counts_requests_once_in_either_design(self):
        for i in (1, 2):
            self.save(str(i), launch(i, "concurrent", changed=True))
        for paths in (self.args[2:], (self.c1, self.s1, self.s2, self.c2)):
            result = self.cli(1, "check", self.job, *paths, *self.pin)
            self.assertEqual((result["status"], result["changed_requests"]), ("changed", 1))
        self.save("1", launch(1, "concurrent"))  # One repeat disagrees.
        self.cli(2, *self.args, *self.pin)

    def test_plan_pin_and_design_are_required(self):
        for suffix in ((), self.pin * 2, ("--plan-sha256", "0" * 64)):
            self.cli(2, *self.args, *suffix)
        for paths in ((self.s1, self.c1, self.s2, self.c2), (self.s1, self.c1, self.c1, self.s2),
                      (self.s1, self.c1, self.c2), (self.s1, self.c1, self.c2, self.s2, self.s1)):
            self.cli(2, "check", self.job, *paths, *self.pin)
        self.job.write_bytes(self.job.read_bytes().rstrip())
        self.cli(2, *self.args, *self.pin)

    def test_repinning_an_invalid_plan_does_not_validate_it(self):
        for change in (dict(request_sha256=digest("first")), dict(cached_tokens=5),
                       dict(cached_tokens=-1), dict(prompt_tokens=True), dict(cached_tokens=0.0),
                       dict(request_sha256="A" * 64), dict(extra=PRIVATE)):
            with self.subTest(change=change):
                obj = plan()
                obj["requests"][1].update(change)
                self.save("plan", obj)
                self.cli(2, "validate", self.job, "--plan-sha256", sha256(self.job.read_bytes()).hexdigest())

    def test_time_overlap_alone_cannot_establish_a_shared_batch(self):
        for i in (1, 2):
            self.save(str(i), launch(i, "concurrent", split=range(4)))
        self.cli(2, *self.args, *self.pin)

    def test_shared_prefill_does_not_imply_shared_decode(self):
        for i in (1, 2):
            self.save(str(i), launch(i, "concurrent", split=(2, 3)))
        report = self.cli(0, *self.args, *self.pin)
        self.assertIn("incomplete_shared_decode", report["warnings"])
        for row in report["launches"][1:3]:
            self.assertEqual((row["shared_batches"], row["shared_decode_batches"]), (2, 0))
            self.assertEqual(row["requests_with_shared_decode"], 0)
        self.cli(2, *self.args, *self.pin, "--require-shared-decode")

    def test_strict_decode_checks_membership_at_the_requested_level(self):
        decode = "--require-shared-decode"
        internal = "--require-shared-microbatches"
        for i, mode in enumerate(("serial", "concurrent", "concurrent", "serial")):
            self.save(str(i), partition(launch(i, mode), shared=True))
        report = self.cli(0, *self.args, *self.pin, decode, internal)
        self.assertEqual(report["launches"][1]["shared_decode_microbatches"], 2)
        self.cli(2, *self.args, *self.pin, decode, decode)
        self.cli(2, "validate", self.job, *self.pin, decode)
        # Share each prefill internally. Split every later decoding step.
        for i in (1, 2):
            record = partition(launch(i, "concurrent"), shared=True)
            for batch in record["events"][4:6]:
                batch["microbatches"] = [[member] for member in batch["members"]]
            self.save(str(i), record)
        report = self.cli(0, *self.args, *self.pin, decode)
        self.assertIn("incomplete_shared_microbatch_decode", report["warnings"])
        self.cli(0, *self.args, *self.pin, internal)
        self.cli(2, *self.args, *self.pin, internal, decode)
        self.cli(2, "validate", self.job, self.c1, *self.pin, decode, internal)

    def test_batch_end_must_follow_each_member_start(self):
        item = launch(1, "concurrent")
        events = item["events"]
        for i in (1, 0):  # First one request starts too late, then both.
            events[i]["t_ns"] = events[2]["t_ns"]
            self.save("1", item)
            self.cli(2, "validate", self.job, self.c1, *self.pin)

    def test_serial_control_cannot_have_overlapping_occupancy_even_with_singleton_batches(self):
        item = launch(1, "concurrent", split=range(4))
        self.save("1", dict(item, mode="serial"))
        self.cli(2, "validate", self.job, self.c1, *self.pin)

    def test_shared_microbatches_must_be_observed_when_required(self):
        strict = (*self.args, *self.pin, "--require-shared-microbatches")
        self.cli(2, *strict)
        for shared in (False, True):
            for i, mode in enumerate(("serial", "concurrent", "concurrent", "serial")):
                self.save(str(i), partition(launch(i, mode), shared=shared))
            report = self.cli(0, *self.args, *self.pin)
            count = 4 if shared else 0
            self.assertEqual([r["shared_microbatches"] for r in report["launches"]],
                             [0, count, count, 0])
            self.assertEqual("incomplete_shared_microbatches" in report["warnings"], not shared)
            self.cli(0 if shared else 2, *strict)
        self.save("2", partition(launch(2, "concurrent"), shared=False))
        self.cli(2, *self.args, *self.pin)  # Logical schedule matches, internal schedule drifted.

    def test_partial_or_inconsistent_microbatch_records(self):
        record = partition(launch(1, "concurrent"), shared=True)
        self.save("1", record)
        self.cli(2, *self.args, *self.pin)  # Data present on only one launch.
        a, b = record["events"][3]["members"]
        for groups in (None, [], [[]], [[a]], [[b, b]], [[a, dict(b, tokens=1)]],
                       [[a, dict(b, attempt_id=PRIVATE)]],
                       [[dict(a, tokens=1), dict(a, tokens=2), b]]):
            with self.subTest(groups=groups):
                item = deepcopy(record)
                if groups is None:
                    del item["events"][3]["microbatches"]
                else:
                    item["events"][3]["microbatches"] = groups
                self.save("1", item)
                self.cli(2, "validate", self.job, self.c1, *self.pin)

    def test_repeat_must_preserve_actual_schedule_even_at_equal_shared_batch_counts(self):
        self.save("1", launch(1, "concurrent", split=(2,)))
        self.save("2", launch(2, "concurrent", split=(3,)))
        for path in (self.c1, self.c2):
            self.cli(0, "validate", self.job, path, *self.pin)
        self.cli(2, *self.args, *self.pin)

    def test_fresh_launch_and_attempt_ids_across_repeats(self):
        old = launch(1, "concurrent")
        new = launch(2, "concurrent")
        for item in (dict(new, launch_id=old["launch_id"]), dict(old, launch_id=new["launch_id"])):
            self.save("2", item)
            self.cli(2, *self.args, *self.pin)

    def test_attempt_coverage_order_and_evidence_binding(self):
        item = launch(1, "concurrent")
        a, b = item["attempts"]
        for attempts in ([a], [a, b, b], [b, a], [a, a], [a, dict(b, status="retry")],
                         [a, dict(b, status="failed")], [a, dict(b, output_tokens=2)],
                         [a, dict(b, request_sha256=digest("different"))],
                         [a, dict(b, output_sha256=digest("different"))]):
            with self.subTest(attempts=attempts):
                self.save("1", dict(item, attempts=attempts))
                self.cli(2, *self.args, *self.pin)
        self.save("1", dict(item, settings_sha256=digest("other settings")))
        self.cli(2, *self.args, *self.pin)

    def test_identical_output_token_digests_require_the_same_length_across_requests(self):
        def shorter_second(number, changed):
            item = launch(number, "concurrent", changed=changed)
            item["attempts"][1].update(output_tokens=2, output_sha256=digest("answer-0"))
            item["events"][5]["members"].pop()  # Still accounts for every decoded token.
            item["events"][6]["output_sha256"] = digest("answer-0")
            self.save(str(number), item)

        shorter_second(1, changed=False)  # Same digest and conflicting lengths within this launch.
        self.cli(2, "validate", self.job, self.c1, *self.pin)
        for i in (1, 2):
            shorter_second(i, changed=True)
        self.cli(0, "validate", self.job, self.c1, *self.pin)
        self.cli(2, *self.args, *self.pin)  # Now the conflict is only with a serial request.

    def test_malformed_scheduler_events_withhold_a_verdict(self):
        item = launch(1, "concurrent")
        a, b = item["events"][2]["members"]
        for index, change in (
                (0, dict(seq=True)), (1, dict(seq=1)), (1, dict(t_ns=-1)), (2, dict(t_ns=1)),
                (0, dict(prompt_tokens=5)), (1, dict(cached_tokens=1)), (0, dict(cached_tokens=False)),
                (0, dict(request_sha256=digest("second"))), (1, dict(attempt_id=a["attempt_id"])),
                (2, dict(members=[])), (2, dict(members=[a, a])), (2, dict(members=[a, b, b])),
                (2, dict(members=[a, dict(b, tokens=True)])), (2, dict(members=[a, dict(b, tokens=0)])),
                (3, dict(members=[a, b])), (4, dict(members=[a, dict(b, attempt_id=PRIVATE)])),
                (5, dict(kind=PRIVATE)), (6, dict(attempt_id=a["attempt_id"])),
                (7, dict(output_sha256=digest("wrong"))), (7, dict(extra=PRIVATE))):
            with self.subTest(index=index, change=change):
                record = deepcopy(item)
                record["events"][index].update(change)
                self.save("1", record)
                self.cli(2, "validate", self.job, self.c1, *self.pin)

    def test_token_totals_cannot_mask_invalid_decode_steps(self):
        item = launch(1, "concurrent")
        # Two output tokens in one step, none for this request in the next.
        item["events"][4]["members"][0]["tokens"] = 2
        item["events"][5]["members"].pop(0)
        self.save("1", item)
        self.cli(2, "validate", self.job, self.c1, *self.pin)

    def test_unreadable_inputs_and_ambiguous_json(self):
        data = self.c1.read_bytes()
        for raw in (b"[]", b"\xff", b'{"mode":"private-schedule",' + data[1:], data[:-4]):
            self.c1.write_bytes(raw)
            self.cli(2, *self.args, *self.pin)
        self.c1.unlink()
        self.cli(2, *self.args, *self.pin)


if __name__ == "__main__":
    unittest.main()
