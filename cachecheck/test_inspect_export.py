"""Offline checks. See examples/inspect for the native integration exercise."""

from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import inspect_export as cli
import inspect_reader as reader
import replay
from test_trace_import import support_trace


SECRET = "private-never-print-this"


class NativeEvidence(unittest.TestCase):
    def setUp(self):
        self.sample = Obj(id=SECRET, epoch=1, completed_at=True, error=None, limit=None, error_retries=[])
        self.log = Obj(samples=[self.sample], status="success", error=None, invalidated=False)
        choice = dict(finish_reason="stop", message={"content": "ok"})
        self.call = Obj(request={"model": "test"}, response={"choices": [choice]}, error=False, call_refs=None)
        output = Obj(model="test", response_id=None, completion="ok", usage=None,
                     choices=[Obj(stop_reason="stop", message=Obj(content="ok", role="assistant", tool_calls=None))])
        self.event = Obj(cache=None, pending=False, error=None, origin="agent", utility=False,
                         traceback=None, traceback_ansi=None, output=output, model="openai/test",
                         timestamp=2, completed=3, retries=0, request_ids=[Obj(id=SECRET, status=200)],
                         call=self.call)

    def test_status_id_and_epoch_are_mandatory(self):
        select = lambda: reader._select(self.log, SECRET, 1)
        self.assertIs(select(), self.sample)
        for obj, key, value, code in (
                (self.log, "status", "cancelled", "unfinished_log"),
                (self.log, "invalidated", True, "unfinished_log"),
                (self.sample, "error", SECRET, "unfinished_sample"),
                (self.sample, "limit", "time", "unfinished_sample"),
                (self.sample, "epoch", 2, "ambiguous_or_missing_sample"),
                (self.sample, "error_retries", [SECRET], "sample_retried"),
                (self.log, "samples", [self.sample] * 2, "ambiguous_or_missing_sample")):
            with self.subTest(key=key), patch.object(obj, key, value), self.assertRaisesRegex(reader.Hold, code):
                select()

    def test_single_attempt_order_and_raw_evidence(self):
        self.assertEqual(reader._row(self.event, 2)["request_id"], SECRET)
        with self.assertRaisesRegex(reader.Hold, "overlapping_calls"):
            reader._row(self.event, 2.1)
        for obj, key, value, code in (
                (self.event, "retries", 1, "model_retried"),
                (self.event, "request_ids", self.event.request_ids * 2, "model_retried"),
                (self.event, "request_ids", [Obj(id=SECRET, status=429)], "unsuccessful_request"),
                (self.event, "request_ids", [Obj(id="", status=200)], "invalid_request_id"),
                (self.event, "completed", 1, "overlapping_calls"),
                (self.event, "pending", True, "incomplete_model_event"),
                (self.event, "cache", "read", "cached_response"),
                (self.event, "origin", "scorer", "non_agent_call"),
                (self.event, "traceback", SECRET, "incomplete_model_event"),
                (self.event, "model", "openai/different", "model_mismatch"),
                (self.event.output, "response_id", SECRET, "output_mismatch"),
                (self.event.output, "completion", SECRET, "output_mismatch"),
                (self.event.output.choices[0], "stop_reason", "max_tokens", "output_mismatch"),
                (self.event, "utility", True, "non_agent_call"),
                (self.event, "call", None, "missing_raw_call"),
                (self.call, "response", None, "missing_raw_call"),
                (self.call, "error", True, "incomplete_model_event"),
                (self.call, "call_refs", [[0, 1]], "incomplete_model_event")):
            with self.subTest(key=key), patch.object(obj, key, value), self.assertRaisesRegex(reader.Hold, code):
                reader._row(self.event, 1)

    def test_lookups_must_be_unambiguous_and_bounded(self):
        call = dict(request={}, call_refs=[[0, 1]], call_key="messages")
        event = dict(event="model", call=call, uuid="a", timestamp="2026-01-01T00:00:00Z")
        sample = dict(id=1, epoch=1, events=[event], events_data=dict(calls=[{"content": "attachment://a"}]),
                      attachments={"a": "attachment://literal"})
        reader._raw_sample(sample)
        for refs in ([], [[0, 2]], [[-1, 1]], [[0, True]], [[1, 1]]):
            with patch.dict(call, call_refs=refs), self.assertRaisesRegex(reader.Hold, "invalid_call_refs"):
                reader._raw_sample(sample)
        for obj, fields, reason in (
                (sample, dict(epoch=True), "invalid_sample"),
                (sample, dict(attachments={}), "missing_attachment"),
                (sample, dict(attachments={"a": "<redacted>"}), "redacted_call"),
                (sample, dict(events=[event, event]), "invalid_event_id"),
                (event, dict(retries=False), "invalid_attempt_metadata"),
                (event, dict(request_ids=[dict(id="x", header="X", status=200.0)]), "invalid_attempt_metadata"),
                (call, dict(error="false"), "invalid_attempt_metadata"),
                (call, dict(request={"messages": []}), "invalid_call_refs")):
            with patch.dict(obj, fields), self.assertRaisesRegex(reader.Hold, reason):
                reader._raw_sample(sample)

    def test_metadata_cannot_round_or_replace_request_fields(self):
        for content in (b'{"a":1,"a":2}', b'{"temperature":1e-1000}',
                        b'{"temperature":NaN}', b'{"temperature":0.1000000000000000001}'):
            with self.assertRaises(reader.Hold):
                reader._check_json(content)
        reader._check_json(b'{"temperature":0.0}')
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bad.eval"
            with ZipFile(path, "w") as archive:
                archive.writestr("header.json", "{}")
                archive.writestr("samples/sample_epoch_1.json", '{"key":1,"key":1}')
            with self.assertRaisesRegex(reader.Hold, "duplicate_field"):
                reader._source(path)
            with patch.object(reader, "MAX_EXPANDED", 4), self.assertRaisesRegex(reader.Hold, "invalid_archive"):
                reader._source(path)


class InspectExport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix=SECRET)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.out, self.ledger, self.log = root / "plan", root / "ledger", root / "log.eval"
        self.log.touch()
        self.args = ["import", str(self.log), "--expected", "3", "--target", "2",
                     "--epoch", "1", "--sample-id", SECRET]
        self.rows, self.wire = [], []
        for i, row in enumerate(support_trace(), 1):
            body = row["request"]
            self.wire.append(dict(request=deepcopy(body), response_id=row["response"]["id"],
                                  status_code=200, position=i))
            sdk = dict(reversed(list(body.items())))
            sdk["extra_headers"] = {"x-irid": SECRET}
            self.rows.append(dict(request=sdk, response=row["response"], request_id=SECRET + str(i)))

    def native(self, args, folder, report):
        path = folder / "calls.jsonl"
        path.write_bytes(b"".join(replay._encode(r) + b"\n" for r in self.rows))
        return path

    def check(self, *args, reason=None, **options):
        argv = [*self.args, *map(str, args)]
        if options.get("ledger"):
            self.ledger.write_bytes(b"".join(replay._encode(r) + b"\n" for r in self.wire))
            argv.extend(["--ledger", str(self.ledger)])
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err), patch.object(cli, "_native", self.native):
            code = cli.main(argv)
        self.assertEqual(err.getvalue(), "")
        self.assertNotIn(SECRET, out.getvalue())
        r = json.loads(out.getvalue())
        self.assertEqual((code, r["exit_code"]), (2, 2) if reason else (0, 0), r)
        if reason:
            self.assertEqual(r["reason"], reason, r)
            self.assertTrue(r["next_step"])
        return r

    def test_dry_run_does_not_emit_prompts_or_write_a_plan(self):
        r = self.check()
        self.assertEqual((r["status"], r["wire_ledger_checked"], r["request_ids"]), ("valid_sample", False, 3))
        self.assertFalse(self.out.exists())
        self.check("--epoch", 2, reason="duplicate_option")
        self.check("--compact", "--compact", reason="invalid_arguments")
        self.check("--history", "transformed", "--compact", reason="compact_requires_append_only")

    @unittest.skipUnless(os.name == "posix", "private plan output uses POSIX permissions")
    def test_original_wire_order_and_private_no_overwrite(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                out = self.out.with_name(str(compact))
                r = self.check("--out", out, *(["--compact"] if compact else []), ledger=True)
                self.assertTrue(r["wire_ledger_checked"])
                self.assertEqual(r["plan_schema_version"], 2 if compact else 1)
                self.assertEqual(out.stat().st_mode & 0o777, 0o600)
                data = out.read_bytes()
                plan = replay._plan(json.loads(data))
                self.assertEqual([replay._encode(q) for q in replay._bodies(plan)],
                                 [replay._encode(row["request"]) for row in self.wire])
                self.check("--out", out, reason="private_output_failed")
                self.assertEqual(out.read_bytes(), data)

    def test_missing_or_repeated_attempt_identifiers(self):
        self.rows[1]["request_id"] = None
        self.check(reason="missing_request_id")
        self.assertEqual(self.check(ledger=True)["request_ids"], 2)
        self.rows[1]["request_id"] = self.rows[0]["request_id"]
        self.check(ledger=True, reason="invalid_request_id")

    def test_ledger_must_match_every_call(self):
        original = deepcopy(self.wire)
        for field, value in (("status_code", 500), ("position", True), ("response_id", SECRET),
                             ("request", {}), ("status_code", 200.0)):
            self.wire = deepcopy(original)
            self.wire[0][field] = value
            self.check("--out", self.out, ledger=True, reason="ledger_mismatch")
        self.wire = deepcopy(original)
        m = self.wire[0]["request"]["messages"]
        m[0] = dict(reversed(list(m[0].items())))
        self.check(ledger=True, reason="ledger_mismatch")
        for rows in (original[:-1], original + original[:1], original[::-1]):
            self.wire = rows
            self.check(ledger=True, reason="ledger_mismatch")
        self.assertFalse(self.out.exists())

    def test_missing_raw_data_cannot_be_reconstructed_from_the_ledger(self):
        self.rows.pop()
        self.check(ledger=True, reason="call_count_mismatch")

    def test_attempt_metadata_and_unknown_overrides_block_output(self):
        response = self.rows[1]["response"]
        response["retried"] = True
        self.check("--out", self.out, reason="retry_or_invalid_attempt")
        del response["retried"]
        self.rows[1]["request"]["extra_headers"]["Authorization"] = SECRET
        self.check("--out", self.out, reason="unsupported_headers")
        self.assertFalse(self.out.exists())

    def test_failure_of_reader_never_echoes_inputs(self):
        for failure in (OSError(SECRET), cli.subprocess.TimeoutExpired(SECRET, 5)):
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err), patch.object(cli.subprocess, "run", side_effect=failure):
                self.assertEqual(cli.main(self.args), 2)
            self.assertEqual(err.getvalue(), "")
            self.assertNotIn(SECRET, out.getvalue())
            self.assertEqual(json.loads(out.getvalue())["status"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
