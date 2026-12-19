# CacheCheck changes

## Unreleased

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
