# Check a model upgrade using saved chat responses

A support router gets two of three warm requests right in both releases. The delivery request on line 2 now goes to the wrong team. Correcting the billing request on line 1 keeps the total unchanged. This example shows how a job can flag the affected release while keeping prompts and answers local.

Use this adapter with Python 3.8 or newer and a controlled workload. It consumes a small JSON Lines envelope around a plain chat completion and a binary grade you already computed. Your application owns the requests, cache setup and scoring. The adapter never sends a request or executes a model response.

## Try four decisions offline

Install CacheCheck 0.10.0 in a fresh environment. The example assumes a POSIX shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install llm-cachecheck==0.10.0
llm-cachecheck-chat demo --keep example
```

Use a new folder each time, or omit `--keep` to remove temporary data automatically. On Windows use the virtual environment's Python executable. The demo checks the process status and JUnit counts for four synthetic candidates, then exits 0 if all expectations hold.

| File compared with baseline | Expected exit | Reason |
|---|---:|---|
| clean.jsonl | 0 | Same grades and no new disagreements |
| regression.jsonl | 1 | One warm loss and one warm recovery, unchanged totals |
| invalid.jsonl | 2 | One response identifies a different service model |
| incomplete.jsonl | 3 | One cold request lacks a measured cache count |

## Check counter coverage first

```sh
llm-cachecheck-chat telemetry example/baseline.jsonl --expected 12
llm-cachecheck-chat telemetry example/incomplete.jsonl --expected 12
```

The first command reports six positives and six measured zeros. The second intentionally exits 3 with six positives, five zeros and one unknown. Each line needs a `response` object with a unique ID, one completed chat or text choice, and a supported finish reason (`stop`, `length` or `max_tokens`). Other fields on the outer record are ignored. Use the expected number of **responses**, including repeats. Cache counts come from `response.usage.prompt_tokens_details.cached_tokens` or `response.timings.cache_n`. If both appear, they must agree. A missing counter or prompt count stays unknown.

Exit 0 means every response had a usable reported counter, even if all were zero. Invalid counts, contradictory counters, duplicate IDs, partial completions and a wrong record count return 2. Without a reported total, the completion count can be missing or null. A supplied count must be a nonnegative integer. Chat responses must include text, reasoning or audio. Keep a separate record of cache controls. This diagnostic does not test that warm requests hit, that controls were cold, that prompts matched or that grades changed. Never use it alone to approve a release.

All three commands check the response, choice and chat message before reducing the record. Omit optional status fields or supply `completed`. A non-null `delta` or `incomplete_details`, including an empty object, or a reported truncated input makes the record invalid. An output stopped by the length cap can still be graded. Known reasoning, audio, accepted prediction and rejected prediction counts in `usage.completion_tokens_details` must be null or nonnegative integers. Each must fit the reported completion count when present. The telemetry diagnostic allows plausible audio and reasoning counts. A paired text comparison requires both to be absent, null or zero.

## Compare recorded scores

For a release using service records, use the [combined collector](../answer_key/COLLECT.md#require-both-trace-checks-in-one-job) with `graded=True`. Require the trusted collector to exit 0 and emit one current JSON result with `exit_code` 0 and `both_traces_checked` equal to boolean `true`. Hold on anything else. The installed `compare` command checks scores and controls in the files. It does not check the two service traces.

Use the absolute minimum your product requires on **each** path. Even if both paths meet it, losing a previously correct answer or introducing a split triggers review. This command intentionally exits 1.

Separate path totals can hide different failed questions. If the release needs the same cases correct on both paths, use the [optional graded job](../answer_key/README.md#require-the-same-questions-to-pass-both-paths) with protected `minimum_both`. The installed command below checks per-path floors only.

```sh
llm-cachecheck-chat compare example/cases.jsonl \
  example/baseline.jsonl example/regression.jsonl \
  --expected 3 --cases-sha256 "$(cat example/cases.sha256)" \
  --min-correct 2 --junit example/decision.xml
```

For a real job, protect the reviewed cases, digest, expected size, minimum and baseline separately from the candidate. Record the SHA-256 of the exact UTF-8 cases file before collection. Retain the original bytes, including line endings. Never derive the expected digest from a candidate delivery. The file is trusted only as far as the operator and storage protecting it.

**Pin both exports.** An unrelated but complete rerun can use the same model name and hide a loss. Have the trusted collector record each export's lowercase SHA-256 when it closes the file. Bind those values to the intended builds in protected job settings. For a standalone score comparison, add `--baseline-sha256 "$BASELINE_SHA256" --candidate-sha256 "$CANDIDATE_SHA256"` to `compare`. Supply both options together. A missing partner or changed file, even a line-ending change, exits 2. The check hashes the bytes as it reads them. Omitting both options preserves the original comparison and leaves export selection to the operator. A digest cannot prove which model produced a response.

Run in a private directory. Record the process exit directly. Hold the deployment on **every nonzero exit**. A failed job may have no XML report. Use a fresh JUnit path each time. Review the JSON summary and warnings even after a pass. A score-only pass cannot approve the release. No command certifies that the underlying builds are different or that the grade is correct.

For exit 1, the [private replay example](../answer_key/README.md#review-a-hold-privately) locates changed questions or missed floors by line in the original cases file. It requires the protected count, minimum and all three file digests for that job attempt. The `--locate-graded` option belongs to the separate example script. Keep its output out of shared logs.

## Connect your own evaluation

For a fixed, exact answer key, the [catalog example](../answer_key/README.md) grades the saved text and locates the questions that changed. The steps below accept your existing binary grades.

1. Freeze one case per line in evaluation order. Each row has exactly `id` (unique string), `question` (the exact original question) and `request` (the approved JSON request body without a cache switch). The separate question lets the CSV preserve the original question digest when a prompt includes instructions. Repeated questions or identical message sequences are rejected.
2. For each case measure **A1, B1, B2, A2**. A means a verified warm read, B a cold control. Exclude ungraded primes. Preserve the real request order. Every arm must visit cases in plan order and each question must have all four arms in the stated sequence. Whole passes and case-by-case runs both work. Across two builds the entire sequence must agree. Do not sort, fill in, relabel or drop observations to force a pass.
3. Save one UTF-8 JSON object per scored request. Use the five fields below. Capture the service reply before an SDK defaults omitted counters to zero. Use a unique service response ID. Each response can be used only once. Never export authorization headers, cookies or API keys.
4. Keep the full model identity, weights, deployment, tokenizer, template, scorer code and answer keys, timestamps and cache isolation evidence in separate trusted records. Verify those controls before comparing. Server fingerprints can differ between builds. Within one build they must remain constant or be absent throughout. The two builds must agree on whether fingerprints are reported.

**Check the actual serving route for every reply.** A rollout can send all candidate requests back to the baseline while preserving the model alias and returning fresh IDs. The 0.10.0 chat adapter checks fingerprint consistency within each build. It cannot tell which fingerprint you intended. Use the [collector example](../answer_key/COLLECT.md#verify-where-each-request-ran) to check deployment and template against independent service traces. The optional fingerprint settings there belong to the exact-answer example only.

The [trace check](../answer_key/COLLECT.md#verify-the-scored-attempts) also accepts the five-field rows below. It checks every scored attempt in order against independent service records. Stop the job if a join is missing or ambiguous. The installed command cannot reconstruct that evidence from your exports.

For [queued requests](../answer_key/COLLECT.md#queued-requests), verify when the service executed each request. Dispatch numbers can increase even when cold B1 runs before warm A1.

```python
# Inside your existing scorer, after validating that the request completed.
# Open the private output once, in exclusive creation mode with umask 077.
import json
row = {"id": case_id, "run": run_name, "request": actual_request_body,
       "response": raw_response_body, "correct": original_binary_grade}
print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=private_output)
```

The accepted subset is deliberately narrow. See `demo.py` for complete synthetic records.

| Field | Accepted representation |
|---|---|
| `id`, `run` | The original case ID and one of A1, B1, B2, A2 |
| `request` | Exact case body. One model string across cases, plain role/content messages, temperature 0, one positive integer cap named max_tokens or max_completion_tokens. Optional integer seed, stream false and n=1. The only extra field allowed is cache_prompt, true for A and false for B, present throughout or absent throughout. |
| `response` | Unique nonempty id, matching model, optional system_fingerprint, exactly one assistant text choice with finish_reason stop, length or max_tokens, and usage. Only completed text is supported. Tool calls, refusals, partial streams and reasoning or audio outputs are unsupported. |
| `response.usage` | Integer prompt_tokens before subtraction, positive completion_tokens within the cap, and prompt_tokens_details.cached_tokens. The alternative timings.cache_n on the response is accepted. If both are present, they must agree. A literal zero is a measurement. A missing cache count stays blank. A reported total must add up. Text requests require prompt_tokens_details.audio_tokens to be absent, null or integer zero. |
| `correct` | JSON true or false, or integer 1 or 0. Use the original deterministic scorer, including for truncated responses. Never convert an absent score to a failing grade. |

Each physical JSONL line is limited to 8 MiB including the newline. Each file is read once. Memory grows with the number of cases and response IDs. Invalid files, repeated flags and mismatched controls fail with exit 2. JSON and JUnit output use aggregate counts and fixed codes. They can still be sensitive on small workloads. Do not publish raw logs, private CSVs or digest lists. The adapter cannot authenticate service claims or detect an SDK that filled in missing measurements.

## Convert a single run to the standard paired CSV

```sh
llm-cachecheck-chat convert example/cases.jsonl example/baseline.jsonl \
  --expected 3 --cases-sha256 "$(cat example/cases.sha256)" \
  --out example/baseline.csv
```

The single-run decision is about repeated warm versus cold **within** this build. The example exits 1 and writes a complete CSV because one question already has a stable split. Comparing the same behavior in a second, unchanged build can still yield 0. For a score-only review of two builds prefer `compare`, which also checks identities, response ID reuse and chronology before reducing the logs to CSV. A standard CSV alone cannot repeat those checks.

The converter calls the installed evaluator with the full 100% exposure rule. Exit 0 means no repeatable score change, 1 a repeated change, 2 invalid input or output and 3 inconclusive. A valid but incomplete series of measurements retains every row, including blank cache counts, for private examination. Discard any partial file after interruption. Missing rows fail conversion. The Inspect GPU study used its own 90% threshold and needs its original importer.

## Test the integration

From the repository root use the environment containing CacheCheck 0.10.0.

```sh
python -IB cachecheck/examples/recorded_chat/test_conversion.py
python -IB cachecheck/examples/recorded_chat/test_recorded_chat_cli.py
```

The tests run the commands in isolated temporary directories. They include a direct comparison with the installed evaluator and gate and use synthetic inputs only.
