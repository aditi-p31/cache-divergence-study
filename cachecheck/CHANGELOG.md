# CacheCheck changes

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
