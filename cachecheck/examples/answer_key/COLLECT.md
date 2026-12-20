# From two replies to a controlled comparison

Use a trusted private directory, a reviewed copy of the job script and protected job settings. The service operator controls data collection. This example never calls an endpoint. It uses an exact, case-sensitive answer key with no trimming. A truncated answer fails even when its text happens to match.

## Freeze the plan

Select the two deployment identifiers, number of cases, minimum correct on each path, case order and scorer before comparison. Write one UTF-8 JSON object per line in a private plan. Use exactly the columns in [the example](example/plan.jsonl).

| Field | Source |
|---|---|
| `id` | Unique opaque case identifier |
| `question` | Unique question text from the approved evaluation |
| `request` | Approved plain chat request, with a stable model alias, distinct messages, temperature zero and a positive token limit |
| `expected` | Reviewed exact answer, an unpadded nonempty single-line string |

Check for repeated questions before collection. Both approved question text and the full message sequence must be unique within a suite. A new ID alone cannot make a second copy eligible. If the same question occurs in different contexts, use separately planned suites or a distinct original evaluation question that includes its context. Keep the submitted request unchanged. Never add a suffix to force acceptance. Retrying a request does not increase the plan size.

Agree on the [per-path and optional joint minimum](README.md#require-the-same-questions-to-pass-both-paths) for each suite. Keep a separate comparison for any group with its own release threshold.

Protect the answer key. Send only the request to the service. Use the same approved plan for both builds. Save its exact SHA-256 before collecting any replies. On macOS use `shasum -a 256 plan.jsonl`. On Linux use `sha256sum plan.jsonl`. Do not reformat a file after recording its digest. The key is covered by the plan digest.

## Verify where each request ran

An alias can point both builds at the old deployment during a gradual rollout. Fresh replies and correct file digests can still yield a pass. Routing just the warm requests to a different backend can also produce an apparent loss. Check the actual runtime before interpreting either result.

**At collection time** join each reply to an independent serving trace by its unique response ID. Compare the observed deployment and rendered template revision with the protected rollout plan. Use the backend that executed the request, even when a gateway fell back. Require one unambiguous record per reply. A missing or conflicting trace means hold the whole comparison. Keep the trace private.

Here is an example for a collector that can look up a list of `(deployment_id, template_revision)` pairs for each reply. Adapt the lookup to your existing logs. The same check works before exporting pre-graded chat records.

~~~python
def verify_route(response, expected_deployment, expected_template, lookup):
    key = response.get("id")
    expected = (expected_deployment, expected_template)
    if not all(isinstance(s, str) and s.strip() for s in (key, *expected)):
        raise ValueError("incomplete routing control")
    if lookup(key) != [expected]:
        raise ValueError("unverified deployment or template")
~~~

For example, `verify_route(response, "ops-green", "helpdesk/r4", lookup)` stops if the service served that response on `ops-blue` or used template `helpdesk/r3`. Call this on every response before writing it. Stop on errors. Never drop a failing row and continue. Without the required service evidence, keep the comparison descriptive and hold the release check.

**At review time** the exact-answer job can also check two trusted `system_fingerprint` values. If the service reports a stable, distinct value per deployment, set `baseline_fingerprint` and `candidate_fingerprint` in the protected settings before collecting data. Use known values from the approved deployments. Never infer them from an incoming export. With both pins set, a missing or unexpected value in any reply stops the job with exit 2 before it writes XML.

If fingerprints are shared, unavailable or unsuitable for this check, omit **both** keys and rely on independent trace verification. One pin alone or two identical pins are invalid. Even matching pins cannot establish the actual deployment, template, tokenizer, weights or cache state.

## Verify the scored attempts

The route lookup alone cannot detect two cold replies joined to the wrong attempts or a reply from an earlier trial on the same deployment. Use [verify_traces.py](verify_traces.py) inside a trusted collector to check each build against a separate record of the scored attempts. It works with both the raw rows in this example and the five-field rows of the pre-graded chat adapter. It adds no columns to either export.

**Choose the order check first.** The simplest design is to wait for each execution and its cache operations to finish before submitting the next request. Keep evidence of that sequencing. If the client can have more than one request in flight, follow [Queued requests](#queued-requests) below. Dispatch numbers alone cannot establish which request reached the cache first.

1. Before the run, assign a fresh trial ID. Freeze the plan, builds and expected template. Allocate a unique increasing sequence number for each scored dispatch within a build. Preserve the execution order. Separate primes may leave gaps. If overlapping attempts leave the order or cache state ambiguous, hold the run.
2. From the independent runner and service records, identify **all** scored attempts for that trial and build, in the original order. Keep missing or duplicate joins visible. A lookup that returns just the latest reply, an inner join or a dictionary keyed by response ID alone can silently hide a bad run.
3. Map each joined record to the in-memory `Trace` below. Adapt the field names to your logs. The runner supplies the original trial, sequence, case and scheduled arm. The serving trace supplies the actual response ID, deployment, rendered template revision, observed cache state, completion and whether this was a new execution. A warm read reuses prompt state but still requires a fresh response. Never copy the values from the export to make them agree.

~~~python
# Inside the trusted collector, with verify_traces.py beside it.
from verify_traces import Trace, verify_traces

def check_build(rows, service_records, *, trial, deployment, template, cases):
    events = (
        Trace(trial=r.trial, ordinal=r.dispatch_number, case_id=r.case_id,
              arm=r.scheduled_arm, response_id=r.response_id, deployment=r.backend,
              template=r.rendered_revision, cache_hit=r.observed_hit,
              completed=r.completed, fresh=r.new_execution)
        for r in service_records
    )
    verify_traces(rows, events, trial=trial, deployment=deployment,
                  template=template, cases=cases)
~~~

To diagnose a single build, call `check_build` for serial runs or `check_queued_build` for queued runs, once per build, with the approved settings and a read-only view of the exact private rows you will score. The helper consumes the iterators. Keep the original files unchanged and protect their digests. A normal return means that this check found no discrepancy. For a service-backed release check, use the [combined collector](#require-both-trace-checks-in-one-job) below with fresh streams. Separate checks cannot approve a release. On **any** exception, stop before scoring and withhold approval. Keep error details private, including exceptions from service clients.

Use actual booleans for cache hit, completion and freshness. Never convert unknowns to false. The helper checks one trace per reply, trial and attempt identity, increasing dispatch order, warm or cold observations and the planned total. It cannot authenticate a source, detect a false claim repeated by both inputs or prove cache isolation. Keep the scoring job's separate checks for request identity, full plan order, telemetry and answers. The installed CLI does not run this optional collector code.

From this directory, run `python3 -ISB test_traces.py` for synthetic checks of missing, stale, repeated and reordered records.

### Queued requests

Suppose the runner issues warm A1 then cold B1. A queue may serve B1 first. Both replies can have the expected IDs and cache counters. In the same dispatch order, join each record above to three additional fields from the actual serving system.

| Field | Evidence to preserve |
|---|---|
| `clock_id` | Identifier of one monotonic clock and its epoch for the whole build. A restart or a different host clock needs a different ID. |
| `started_ns` | Nonnegative integer nanoseconds at or before the first cache operation. |
| `finished_ns` | Integer nanoseconds after generation and all cache work for the request have finished. |

For example, A1 from 100 to 180 and B1 from 150 to 240 overlap. Hold even though both start times and both end times increase. The conservative check below requires each start to be strictly later than the preceding finish across the entire build, including case boundaries. It holds on ties, reversed or missing times, and changes of clock. Never sort a run into compliance.

~~~python
# Define check_build above first. Pass the joined records in dispatch order.
from verify_traces import iter_serial_attempts

def check_queued_build(rows, service_records, **controls):
    check_build(rows, iter_serial_attempts(service_records), **controls)
~~~

Call `check_queued_build` with the same arguments as `check_build`. Creating the iterator alone performs no checks. This example trusts the clock source and the interval boundaries. Client timestamps, log arrival order or a shared deployment name cannot supply that evidence. If your service cannot provide comparable intervals, hold and collect a serial run. Verify cache resets, ungraded primes and isolation from other traffic separately.

### Require both trace checks in one job

Start with the [offline rehearsal](README.md#rehearse-the-trusted-collector). Run `python3 -IB rehearse.py` here to see a pass, a score regression and a failed cold control. Inspect the `compare_traced` call in [rehearse.py](rehearse.py) for a complete example. Its generated records and corrected replies exist only for the exercise. In your collector use independent runner and service records and the original protected exports.

A completed score alone does not tell you which files the collector checked. For a release using service records, call `compare_traced` in your trusted collector **instead of** running two separate checks and a standalone scoring process. This function checks the same private copies that the job scores. It returns before scoring on a trace failure. The original CLI and `check.py` commands remain available for score-only work.

Run one job per process with a private working directory and `umask 077`. Use the matching 0.5.1 installation and keep the reviewed `check.py` and `verify_traces.py` together beside the trusted collector. Keep the collector and its imports outside the incoming data directory. Disable command tracing and keep both output streams private until inspected.

- Set `protected_settings`, `plan`, `baseline`, `candidate` and `new_xml` to the same five paths as the scoring command below. Use a fresh report path. Protect the settings independently of all incoming files.
- Supply one approved `trial_id`, the shared `template_id` and two distinct deployment IDs from the rollout plan. For exact answers those IDs must match the build fields in the protected settings. For recorded grades give the IDs separately and use the [recorded grade settings](README.md#replay-existing-grades).
- Supply the two independent joined record streams described above as `baseline_records` and `candidate_records`, in dispatch order. Each element needs the attributes shown in `check_build`. Supply the original records, not a consumed iterator or a successful status from another check.
- Use actual booleans. Set `graded=True` for recorded grades or `False` for an exact answer key. Set `queued=True` to require the three service timing fields for both streams. Use `False` only with separate evidence of serial execution on both builds.

If your collector runs as a script with `python -IB collector.py`, isolated mode omits the script directory from the import path. Put these lines near the top of that trusted script, before importing either helper. Only use a directory you control. Never add an incoming data folder to the import path.

~~~python
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
~~~

Then call the comparison from the same script.

~~~python
from check import compare_traced

code = compare_traced(
    protected_settings, plan, baseline, candidate, new_xml,
    trial=trial_id, template=template_id,
    baseline_build=baseline_build, candidate_build=candidate_build,
    baseline_records=baseline_records, candidate_records=candidate_records,
    queued=queued, graded=graded,
)
raise SystemExit(code)
~~~

After adapting the collector to your logs, set `COLLECTOR_DIR` to its absolute trusted directory. From a separate private working directory, with the 0.5.1 virtual environment active, launch your script and keep its exit status. A missing module is a setup failure.

~~~sh
set +x
umask 077
python -IB "${COLLECTOR_DIR:?}/collector.py"
~~~

A pass requires the current process exit 0, one JSON result with `exit_code` 0 and `both_traces_checked` equal to boolean `true`. Hold on anything else. Keep the [usual exit meanings](README.md) for regressions and inconclusive runs. If either stream is missing, fails conversion or disagrees with the captured attempts, expect exit 2 and no new report. Ignore any older XML. A missing result is never a pass.

This checks the joined identities and observations you supply. It cannot detect discarded service records upstream, an incorrect claim repeated in both sources, or a mislabeled machine. Independently check log completeness, response provenance, cache isolation and any externally supplied grades.

After installing `llm-cachecheck==0.5.1`, run `python -IB test_job.py -k collector` here for additional tests of both answer formats, a changed delivery, missing evidence and failures at the end of a stream. A passing self-test does not authorize a release.

## Record both builds

Use the same settings, prompt template and tokenizer. Confirm backend identity, fresh execution, successful completion and cache state from independent service evidence. A single model alias and a token count cannot establish these conditions. Use the [CacheCheck 0.5.1 request and response contract](https://github.com/aditi-p31/cache-divergence-study/tree/32c878a68f2a4db417539729eba07fb2d9637845/cachecheck/examples/recorded_chat) for the accepted subset.

For each question record **A1, B1, B2, A2** in that order. A is a verified warm read, B a verified cold control. Keep the same order in both builds. Exclude separate ungraded primes. Never sort, relabel, discard or fill in missing attempts. Ten cases use 40 scored requests per build, plus any priming. Prefer compatible existing records. New inference can incur costs.

Create a new private JSONL export for each build. The example [baseline](example/baseline.jsonl) and [candidate](example/candidate.jsonl) show every field. Use this mapping inside the trusted collector for each **observed** reply. The response body must preserve the service's original fields, including missing counts. Exclude headers and credentials. A streaming chunk, tool call or reasoning output is outside this example.

~~~python
# Open a new private file for each build, once, with mode "x" and UTF-8 encoding.
import json
record = dict(build=deployment_id, id=case_id, run=observed_arm,
              request=actual_request_body, response=original_response_body)
print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=export)
~~~

The two builds may use different system fingerprints. Within each build require one consistent fingerprint or none, and use the same reporting policy across builds. Each response must carry its own unique ID. The reported counts need positive prompt and completion token totals and a supported cached-token counter. Do not replace a missing value with zero.

## Protect the evidence

Record each export's SHA-256 when the trusted collector closes it. Bind it to the build, role and trial in a location the candidate cannot replace. Using [settings.json](example/settings.json) as a template, fill in the approved case count, floor, two distinct build labels and three stored digests. The example stores them next to the data for demonstration only. Do not derive expected digests from an incoming candidate package at review time. File checks detect changes relative to trusted settings. They cannot authenticate who ran a model or whether the answer key is right.

For a release using service records, run the [combined collector](#require-both-trace-checks-in-one-job) on your trusted settings and exact original files. Require the trusted collector to exit 0 and emit one current JSON result with `exit_code` 0 and `both_traces_checked` equal to boolean `true`. Hold on anything else. Use a fresh, private report directory. The job writes temporary graded data alongside the report while the comparison is running. Check for leftover files after an abrupt interruption. Default output omits case identifiers, paths, prompts and answers. Even totals can be sensitive for small cohorts.

For **score-only review** of exact answers, the following command skips the service checks. Even exit 0 cannot approve a service-backed release.

~~~sh
python -IB check.py "$TRUSTED_SETTINGS" "$PLAN" "$BASELINE" "$CANDIDATE" "$NEW_XML"
~~~

Write down the ordinary decision before inspecting the new comparison. A lost answer justifies investigation. It does not establish why the answer changed. Repeat with verified controls before drawing conclusions.
