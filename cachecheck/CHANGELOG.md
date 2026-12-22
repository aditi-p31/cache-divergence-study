# CacheCheck changes

## Unreleased

- [Concurrency](CONCURRENCY.md) checks recorded serial and shared batches
  offline. Require observed internal microbatches, joint decoding or both.
  An optional [CPU example](examples/concurrency/README.md) exercises the
  difference between overlapping requests and shared model calls.
- [Study](STUDY.md) can require exact cache counts for each probe and pass
  with `compare --require-matched-cache-counts`. Existing comparisons keep
  their previous requirements unless you select this option.
- Check and import one complete [Inspect AI sample](INSPECT.md) offline.
  The optional reader requires Inspect in the same Python environment.
- [Compact replay](REPLAY.md) preserves the original message sequence and
  decoding settings without storing every growing prefix repeatedly.
  Trim calls after a confirmed difference, then verify a fresh set of runs.
- [Serial trials](examples/serial_trial/README.md) can check a version 2
  plan against its private job before collection. Repeated conversations
  with different decoding defaults no longer count as separate controls.
- Live replay, serial and [doctor](DOCTOR.md) checks now reject explicit
  retry indicators and inconsistent attempt or HTTP status metadata.
  Earlier live checks could accept such replies. Keep original logs and
  repeat affected trials with isolated, fresh servers.

Use the same CacheCheck version for recording and comparing replay
receipts. Standard version 1 replay plans remain readable. Compact plans
need a reader that supports schema 2.

## 0.7.0

- [Doctor](DOCTOR.md) checks a saved cold, repeat and disabled sequence. Match
  missing readings to independent per-request measurements in a private copy.
- [Serial trials](examples/serial_trial/README.md) now include starter jobs,
  preparation and loopback collection in the package. New plans bind roles,
  order, request hashes, settings and optional reference answers to each run.
- [Study](STUDY.md) separates complete rankings, winners, shortlists, labels,
  paired accuracy changes and per-pass reuse. Compare two deployments by
  probe with optional checks on matching inputs.
- [Replay](REPLAY.md) can import ordered JSONL with a recorded baseline.
  Append-only continuation is checked by default. Transformed histories
  require explicit selection and separate verification.

### Upgrading existing jobs

The original commands keep their exit codes. Version 1 plans and logs remain
readable. Use the matching example scripts for old jobs. Start new trials
with `llm-cachecheck serial prepare` and keep both arms on the same version.
Version 2 adds plan and session identities. Recollect both arms to obtain
them. Changing the version field on a historical log cannot supply that evidence.

Custom `--probes` messages now require exactly `role` and `content`. Extra
fields such as `name` previously went missing during conversion. For histories
that depend on tool calls, use replay. Incomplete replies, explicit truncation
flags other than `false`, conflicting chat and completion text and inconsistent
llama.cpp timing counters can now stop a comparison. Existing length-limit
rules still apply to each workflow. Keep the originals for diagnosis.

## 0.6.0

- Compare 2–128 passes of complete rankings or categorical verdicts. The offline [stability report](STABILITY.md) separates affected probes from pair counts, including first-pass and later disagreements.
- For a global cache switch, run the same fixed order in two fresh sessions. The [serial trial](examples/serial_trial/README.md) checks per-request counters and tracks shared-prefix reuse on the first pass.
- For isolated request-level tests, use a [matched schedule](CONTROLS.md) that reverses condition order between blocks and checks every priming request.
- [Replay saved chat requests](REPLAY.md) from the start or from a restart point. Validate local cache evidence, repeatability and optional baseline choices before reporting a difference. Tool outputs stay fixed.
- Existing commands and their exit codes are unchanged. The sample answer-key workflow also accepts 0.6.0. Keep plans and receipts from the same version together.

## 0.5.1

- Check for repeated response IDs during server probes and numeric collection. Identical text with new IDs is allowed. Servers that omit IDs throughout remain supported. Verify fresh execution independently and recapture both builds after upgrading.
- Check for audio and reasoning output on every request in the plain numeric collector, including both one-token primes. Recollect both runs to apply these checks.
- Reject contradictory workload settings before a live probe starts. The single-run evaluator also rejects conflicting question counts, plan digests and minimum exposure percentages. Equal values remain valid.
- Supply both `--baseline-manifest-sha256` and `--candidate-manifest-sha256` to `llm-cachecheck-compare` to catch reversed runs or a different run with the same public summary. Use digests of the complete private files recorded separately at collection time. Calls without either option retain their existing behavior.
- Reject failed or partial replies, explicit input truncation and inconsistent completion token details before counting live probes or comparing saved chat exports. Recapture both builds after upgrading to apply the new checks.
- Check cache counters on saved chat or text completions with `llm-cachecheck-chat telemetry`. The command reports measurement availability only. Use `compare` for two controlled, pregraded chat exports, `convert` for a private paired CSV, or `demo` for an offline example.
- Supply both `--baseline-sha256` and `--candidate-sha256` to verify the exact input files for either a CSV or a chat comparison. Existing CSV jobs without these options retain their original behavior for a single value of each setting.
- Reject conflicting policy options on the score gate. New JUnit files are private to their owner on POSIX. Installation checks cover the chat example and both package formats.

## 0.5.0

- Install `llm-cachecheck-score-gate` to compare two fully exposed scored evaluations. It reports lost correct answers, gains and new warm/cold disagreements. Use `--junit` to write one aggregate CI result.
- Set `--min-correct N` to require N correct candidate answers on each path. A baseline with zero correct responses across both paths now returns exit 3 (inconclusive).
- Run `llm-cachecheck-demo --score-gate` to see a new failure that an unchanged total would hide. The [diagnostic example](examples/ci_gate.py) shows a similar case for ungraded probes.
- **Migration required for private manifests.** Version 2 compares digests of the requested model, reported model, llama.cpp filename and serving fingerprint. Capture both builds again with the same 0.5.0 installation. The comparator rejects version 1 manifests. Public summaries retain schema version 1.
- Reject ambiguous JSON fields, responses containing both errors and answers, non-assistant roles and inconsistent token counts. A change in whether a serving identity is reported makes a run inconclusive.

## 0.4.0

- Run an offline demonstration from a checkout or an installed package.
- Use `--share-only` for aggregate reports. A separate optional POSIX manifest records the ordered outcomes, settings and operator-supplied model and environment details.
- Compare verified runs with `llm-cachecheck-compare`. A newly divergent probe is reported even if another probe stopped diverging.
- Collect repeated numeric evaluations from a dedicated local llama.cpp server with `llm-cachecheck-collect`. Read recorded task outcomes offline with `llm-cachecheck-eval`. Use `llm-cachecheck-scores` for an older CSV with a single score on each path.
- Check that the same model and fingerprint are reported throughout a run when available. Reject contradictory counts, unsupported finish reasons and inconsistent repeats. Report length caps independently of answer differences.
- Run the full test suite on pull requests that touch the tool. Verify the six commands from both source and wheel installations before a tagged release.

### Upgrading from 0.3.0

Existing server modes, the standalone script and the full report remain available.
A missing completion count, first-turn cache use or changed finish reason can now
invalidate a probe. A change in reported serving identity makes the run
inconclusive. The aggregate mode has stricter exit rules than the ordinary
diagnostic. See [the guide](README.md#aggregate-reports-for-ci) before using
it in CI. Keep raw reports, manifests and graded CSVs private.
