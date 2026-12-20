"""Exercise the collector controls on invented dispatches only."""
from copy import deepcopy
from io import StringIO
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_traces import Trace, TraceHold, iter_serial_attempts, verify_traces


class ServiceOrder(unittest.TestCase):
    def setUp(self):
        self.first = SimpleNamespace(clock_id="private-epoch", started_ns=0, finished_ns=10)
        self.next = SimpleNamespace(clock_id="private-epoch", started_ns=11, finished_ns=16)

    def test_consume_without_sorting_or_changing_the_records(self):
        records = [self.first, self.next]
        before = deepcopy(records)
        self.assertEqual(list(iter_serial_attempts(iter(records))), before)
        self.assertEqual(records, before)
        with self.assertRaises(TraceHold):
            list(iter_serial_attempts(reversed(records)))

    def test_stop_on_missing_tied_or_overlapping_intervals(self):
        for start, end in ((10, 20), (8, 20), (11, 11), (15, 14), (-1, 10),
                           (11.0, 15), (11, "15"), (None, 15)):
            self.next.started_ns, self.next.finished_ns = start, end
            with self.assertRaises(TraceHold):
                list(iter_serial_attempts([self.first, self.next]))
        self.first.started_ns = False
        with self.assertRaises(TraceHold):
            list(iter_serial_attempts([self.first]))
        del self.first.finished_ns
        self.first.started_ns = 0
        with self.assertRaises(TraceHold):
            list(iter_serial_attempts([self.first]))

    def test_require_one_clock_without_exposing_identifiers(self):
        for clock in ("", " ", None, 3, "private-next", "private-epoch "):
            self.next.clock_id = clock
            with self.assertRaises(TraceHold) as err:
                list(iter_serial_attempts([self.first, self.next]))
            self.assertNotIn("private", str(err.exception))


class Collector(unittest.TestCase):
    def setUp(self):
        self.settings = dict(trial="private-42", deployment="private-main", template="private-v3", cases=2)
        self.events = []
        self.rows = []
        for key in ("private-stop-a", "private-stop-b"):
            for i, arm in enumerate(("A1", "B1", "B2", "A2")):
                reply = key + "-" + str(i)
                self.events.append(Trace("private-42", len(self.events)*3, key, arm, reply,
                                         "private-main", "private-v3", i in (0, 3), True, True))
                self.rows.append(dict(id=key, run=arm, build="private-main", response={"id": reply}))

    def hold(self, rows=None, events=None, **controls):
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as errors:
            with self.assertRaises(TraceHold) as error:
                verify_traces(self.rows if rows is None else rows, self.events if events is None else events,
                              **dict(self.settings, **controls))
        self.assertNotIn("private", str(error.exception))
        self.assertEqual(output.getvalue() + errors.getvalue(), "")

    def test_both_record_formats_preserve_rows(self):
        for raw in (True, False):
            rows = deepcopy(self.rows)
            if not raw:
                for row in rows:
                    row.pop("build")
                    row["correct"] = False
            unchanged = deepcopy(rows)
            verify_traces(iter(rows), iter(self.events), **self.settings)
            self.assertEqual(rows, unchanged)

    def test_missing_or_extra(self):
        self.hold(events=self.events[:-1])
        self.hold(events=self.events+[self.events[-1]])
        self.hold(rows=self.rows[:-1])
        self.hold(rows=self.rows+[self.rows[-1]])
        self.hold(rows=self.rows[:4], events=self.events[:4])
        self.hold(rows=[], events=[])
        self.hold(events=[None]+self.events[1:])

    def test_no_casts_or_missing_values(self):
        for key in ("completed", "fresh", "cache_hit"):
            for value in (None, "yes", False, 1):
                self.hold(events=[self.events[0]._replace(**{key:value})]+self.events[1:])
        for value in (None, 0, True, "no"):
            self.hold(events=self.events[:1]+[self.events[1]._replace(cache_hit=value)]+self.events[2:])

    def test_separate_sources_and_execution_order(self):
        for values in ({"case_id":"private-other"}, {"arm":"A2"}, {"trial":"private-old"},
                       {"response_id":"private-other"}, {"deployment":"private-next"},
                       {"template":"private-v4"}, {"ordinal":-1}, {"ordinal":3},
                       {"ordinal":False}, {"ordinal":4}, {"ordinal":None}):
            self.hold(events=[self.events[0]._replace(**values)]+self.events[1:])
        self.hold(events=[self.events[1], self.events[0]]+self.events[2:])
        self.hold(rows=[dict(self.rows[0],build="private-other")]+self.rows[1:])

    def test_no_duplicate_or_empty_identifiers(self):
        for key in ("", " ", "private\nkey", self.rows[0]["response"]["id"]):
            self.hold(rows=self.rows[:1]+[dict(self.rows[1],response={"id":key})]+self.rows[2:],
                      events=self.events[:1]+[self.events[1]._replace(response_id=key)]+self.events[2:])
        self.hold(rows=self.rows[:1]+[dict(self.rows[1],run="A1")]+self.rows[2:],
                  events=self.events[:1]+[self.events[1]._replace(arm="A1",cache_hit=True)]+self.events[2:])
        self.hold(rows=self.rows[:1]+[dict(self.rows[1],id="extra")]+self.rows[2:],
                  events=self.events[:1]+[self.events[1]._replace(case_id="extra")]+self.events[2:])

    def test_invalid_protected_controls(self):
        for count in (-1, True, 0, 2.0, "2", None):
            self.hold(cases=count)
        for key in ("deployment","template","trial"):
            for value in ("", " ", " private", None, False):
                self.hold(**{key:value})


if __name__ == "__main__":
    unittest.main()
