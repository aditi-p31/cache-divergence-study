# Import the Inspect pilot

The study command already imports its evidence. For an optional check after a completed study, run from the pilot kit root in the same pinned environment. Use a new filename for each reimport. Keep the run directory private. Each of `A1`, `B1`, `B2` and `A2` must contain its original `inspect.json` and the matching `usage.jsonl` written by the capture script. Never rename a partial capture to a finished file. Verify the launch records and environment separately.

```sh
umask 077
RUN_DIR="$PILOT_WORK/study"
python -B -m unittest discover -s adapter
python -B adapter/import_logs.py "$RUN_DIR" --plan paired.csv --out "$RUN_DIR/reimport.csv"
cmp "$RUN_DIR/private.csv" "$RUN_DIR/reimport.csv"
eval_rc=0
llm-cachecheck-eval "$RUN_DIR/reimport.csv" --expected 100 --min-hit-percent 90 \
  --plan-sha256 a70cd04f1cda589d8109d9141101d3ea22e7d48cc0bcadb6a33be20b741b9461 || eval_rc=$?
printf 'Recheck exit %s\n' "$eval_rc"
```

The importer creates a new owner-only CSV and refuses to overwrite a previous result. Exit 0 means the import worked. Exit 2 means the inputs could not be reconciled. The evaluator separately returns 0 for no repeated grade changes, 1 for a repeated change, 2 for invalid input or 3 for inconclusive evidence. Check its coverage, warnings and both directions of change before interpreting scores. Audit discordances privately against the task's original grades and responses.

## Evidence checks

Inspect [sorts its JSON samples by ID](https://github.com/UKGovernmentBEIS/inspect_ai/blob/0faeb24835dff5859402a97dada507f39a7d198d/src/inspect_ai/log/_recorders/json.py#L400-L405). The importer restores request order using the capture file, matches each raw `id` to [Inspect's response_id](https://github.com/UKGovernmentBEIS/inspect_ai/blob/0faeb24835dff5859402a97dada507f39a7d198d/src/inspect_ai/model/_openai.py#L1165-L1204), and checks ordered questions, targets, run times, cache flags, generation settings, one model call, and the numeric scorer. It resolves pooled prompts and hashes only the ordered role and content pairs. The target digest covers compact UTF-8 JSON of the 100 stripped numeric target strings after the final `####` in each pinned answer.

A raw zero is measured. A missing raw counter stays unknown even if Inspect records zero. A recorded conflict stops import. Prompt differences, insufficient exposure and other evaluation decisions appear in the evaluator's report. Never share the CSV, logs or per-request records publicly. The importer cannot authenticate server telemetry, prove an isolated GPU or establish independent authorship. Synthetic tests only exercise the software.
