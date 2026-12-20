"""Optional collector check for either recorded-chat export. No requests or file writes."""
from itertools import zip_longest
from typing import NamedTuple


class Trace(NamedTuple):
    """An in-memory view of one scored attempt from independent service records."""
    trial: str
    ordinal: int
    case_id: str
    arm: str
    response_id: str
    deployment: str
    template: str
    cache_hit: bool
    completed: bool
    fresh: bool


class TraceHold(ValueError):
    """Stop the trial. Only fixed reasons belong in a shared job log."""


def _label(value):
    return type(value) is str and value and value == value.strip() and value.isprintable()


def iter_serial_attempts(records):
    """Yield joined records as consumed, checking one service clock per build.

    Pass this iterator directly to check_build in COLLECT.md. The service
    intervals must cover the cache operations as well as response generation.
    """
    clock = None
    previous_end = -1
    for record in records:
        current = getattr(record, "clock_id", None)
        start = getattr(record, "started_ns", None)
        end = getattr(record, "finished_ns", None)
        if not _label(current) or (clock is not None and current != clock):
            raise TraceHold("missing or inconsistent service clock")
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise TraceHold("missing or invalid service interval")
        if start <= previous_end:
            raise TraceHold("overlapping, tied or reversed service intervals")
        clock, previous_end = current, end
        yield record


def verify_traces(rows, traces, *, trial, deployment, template, cases):
    """Consume a single build in execution order. Stop on any exception.

    Supply all scored attempts, excluding primes. Do not align the streams by
    sorting or discarding unmatched observations. Both scoring jobs still check
    the plan, both builds, response contents, request order and cache telemetry.
    """
    if type(cases) is not int or cases <= 0 or not all(map(_label, (trial, deployment, template))):
        raise TraceHold("invalid trace controls")

    previous = -1
    responses = set()
    observed = set()
    for row, event in zip_longest(rows, traces):
        if len(responses) >= 4 * cases or not isinstance(row, dict) or not isinstance(event, Trace):
            raise TraceHold("missing, extra or unreadable trace or reply")
        if type(event.ordinal) is not int or event.ordinal <= previous:
            raise TraceHold("missing or ambiguous dispatch order")
        previous = event.ordinal
        if (event.trial, event.deployment, event.template) != (trial, deployment, template):
            raise TraceHold("unexpected trial, deployment or template")
        if row.get("build", deployment) != deployment:
            raise TraceHold("unexpected export build")

        response = row.get("response")
        reply = response.get("id") if isinstance(response, dict) else None
        case, arm = row.get("id"), row.get("run")
        if not _label(reply) or not _label(case) or arm not in ("A1", "B1", "B2", "A2"):
            raise TraceHold("missing reply or attempt identity")
        if (event.response_id, event.case_id, event.arm) != (reply, case, arm):
            raise TraceHold("trace and reply disagree")
        if reply in responses or (case, arm) in observed:
            raise TraceHold("duplicate reply or attempt")
        if event.fresh is not True or event.completed is not True:
            raise TraceHold("unconfirmed fresh execution or completion")
        if event.cache_hit is not arm.startswith("A"):
            raise TraceHold("unconfirmed warm or cold control")
        responses.add(reply)
        observed.add((case, arm))
    if len(responses) != 4 * cases or len({case for case, _ in observed}) != cases:
        raise TraceHold("incomplete trial")


def verify_pair(baseline, candidate, settings, *, trial, template, queued,
                baseline_build, candidate_build, baseline_records, candidate_records):
    """Verify both prepared streams before score_gate can write a report."""
    if type(queued) is not bool or baseline_build == candidate_build:
        raise TraceHold("ambiguous order or deployment")
    for role, build, rows, records in (
        ("baseline", baseline_build, baseline, baseline_records),
        ("candidate", candidate_build, candidate, candidate_records),
    ):
        if settings.get(role + "_build", build) != build:
            raise TraceHold("deployment differs from the protected settings")
        source = iter_serial_attempts(records) if queued else records
        events = (Trace(r.trial, r.dispatch_number, r.case_id, r.scheduled_arm,
                        r.response_id, r.backend, r.rendered_revision, r.observed_hit,
                        r.completed, r.new_execution) for r in source)
        verify_traces(rows, events, trial=trial, deployment=build, template=template,
                      cases=settings["cases"])


if __name__ == "__main__":
    import sys
    print("Use verify_traces in your collector. For synthetic checks run python3 -IB test_traces.py.",
          file=sys.stderr)
    sys.exit(2)
