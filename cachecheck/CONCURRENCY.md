# Do the same requests change when the scheduler groups them?

Compare two serial launches and two launches with shared model calls.
CacheCheck checks what the scheduler recorded for each request. It compares
the full generated token sequences by digest. All four launches must have
the same input order, prompt lengths, per-request cache counts and settings.

This offline check is for an instrumented inference loop. **Client timestamps
alone cannot establish batch membership.** If you only have ordinary chat
responses, start with a [serial trial](examples/serial_trial/README.md).
Use a separate experiment for changes in cache policy.

## Try it without a model

Install this checkout in a clean virtual environment. From the repository
root run `python -m pip install ./cachecheck`. The development command is
also available as `python3 concurrency.py` from the `cachecheck` directory.

```sh
llm-cachecheck concurrency demo
llm-cachecheck concurrency demo --example
```

The demo exits 0 after verifying a synthetic change in one of two requests.
Its nested report exits 1. The second command prints the complete **invented**
plan and four launch records for use as a format example. Actual comparisons
print only aggregates and fixed diagnostic codes.

For real inference, the [two-request CPU experiment](examples/concurrency/README.md)
includes a native llama.cpp scheduler, a capture script and negative controls.
The reference run used two fixed prompts. Each of eight grouped calls
included both sequences. Seven were joint decode steps. With a one-token
internal limit, the same eight calls still grouped the inputs, but **zero**
internal microbatches included both. The strict check below correctly withheld
the second comparison. The reported grouping cannot establish simultaneous
hardware execution.

## Design the experiment

1. Select 2–64 distinct requests and their order before measuring. Freeze the
   exact prompt token IDs, expected cache counts, greedy generation settings,
   model weights, tokenizer, engine build, device, runtime and batch limits.
   Keep those settings fixed while varying the grouping. Store the original
   plan file digest separately from the files that collectors produce.
2. Use four fresh, isolated launches. In chronological order use serial,
   concurrent, concurrent, serial or the reverse design beginning and ending
   with concurrent. Keep the plan order for starts and record the actual
   finish order. Never sort the launch files to fit this design.
3. Use an independent attempt record and the scheduler's complete event
   sequence. Preserve failed attempts. An unsuccessful, retried, speculative,
   cancelled, truncated or unaccounted request invalidates the experiment.
   For a fixed output length experiment, reaching the planned sample count
   is normal completion. A transport cut or missing final sample is a failure.
4. For serial launches, finish each request before starting the next. For
   concurrent launches, every request must participate in at least one
   shared model call. If sharing during decode or inside the engine matters,
   select the appropriate requirements before collecting data.
5. Keep raw logs, settings, digests and IDs private. Verify isolation, real
   launch order and completeness at the source. Reusing a capture with
   changed IDs or discarding failed launches can defeat these checks.

## Run the check

Set `PLAN_SHA256` to the saved lowercase file digest. The first command
checks the plan. The second checks a single launch for collection problems.
Neither compares outputs. Pass four files in actual order to `check`.

```sh
llm-cachecheck concurrency validate plan.json --plan-sha256 "$PLAN_SHA256"
llm-cachecheck concurrency validate plan.json shared1.json --plan-sha256 "$PLAN_SHA256"
llm-cachecheck concurrency check plan.json serial1.json shared1.json shared2.json serial2.json \
  --plan-sha256 "$PLAN_SHA256" --require-shared-microbatches --require-shared-decode
```

| Requirement | What each concurrent request must have done at least once |
|---|---|
| Default | Joined a logical model call containing another request. A shared prompt prefill is sufficient. |
| `--require-shared-decode` | Fed back a generated token in a logical call with another request doing the same. |
| `--require-shared-microbatches` | Appeared with another request in a recorded internal partition of a model call. |
| Both flags | Decoded with another decoding request in the same recorded internal partition. |

For a one-token output there is no feedback step. A shared-decode requirement
will be inconclusive. Every launch must include complete internal partition
records or all four must omit them. When omitted, microbatch counts are
`null`. A measured count of zero means no grouping at that level.

## Interpret the result

| Exit | Status | Meaning for `check` |
|---|---|---|
| 0 | `agreement` | Both runs per mode repeated and every request produced the same tokens across modes. |
| 1 | `changed` | Both runs per mode repeated and at least one request produced different tokens across modes. |
| 2 | `inconclusive` | The requested comparison could not be verified. Preserve the original records and investigate the reason. |

`changed_requests` counts each planned request once. Both runs within each
mode must repeat the outputs, start and finish order, group membership,
token counts and any internal partitions. Timestamps may differ.
`overlap_ns` counts time with at least two active requests on the scheduler
clock, once per interval regardless of the number active. It includes waiting.
`shared_decode_batches` and `shared_decode_microbatches` count groups with
at least two sequences feeding back generated tokens. Review warnings about
unobserved or incomplete sharing. These runs cannot measure a speedup, prove
why an answer changed or certify correctness.

| Reason | Next check |
|---|---|
| `plan_digest_mismatch` or `settings_changed` | Recover the original files and check the deployed build, model and decoding configuration. |
| `cache_exposure_changed` | Check the actual prompt length and measured cached tokens for each start. A missing count cannot be replaced with zero. |
| `incomplete_shared_batches` | Confirm per-call membership. Overlapping active requests can still take turns. |
| `missing_microbatches`, `partial_microbatches` or `microbatch_mismatch` | Capture every internal partition, including singleton groups. Reconcile membership and token counts with the parent call. |
| `incomplete_shared_microbatches` or `incomplete_shared_decode` | Review the actual splitting and steps. Preserve this result if the intended schedule was never realized. |
| `inconsistent_repeats` or `schedule_changed` | Examine same-mode variability and execution order before interpreting differences between modes. |

## Private JSON contract

Use one UTF-8 JSON object per file. Fields are required unless marked optional.
Reject ambiguous attempts at collection. Do not infer IDs from equal token
counts, timestamps or slot numbers. Use printable nonempty IDs up to 128
characters without surrounding whitespace. Numbers below are integers.
Use lowercase SHA-256 hex digests. For token sequences hash the compact UTF-8
JSON array of ordered integer token IDs, including every sampled token
under the same stopping convention. Example Python encoding for a digest
is `hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()`.

- **Plan**, up to 128 KiB. Set `schema_version` to 1, `settings_sha256` to
  the digest of the fixed configuration and `requests` to an ordered list.
  Each entry has a unique `request_sha256`, positive `prompt_tokens` and
  `cached_tokens` between zero and one less than the prompt length. The
  last fresh prompt token is needed to sample the first output. Pin the
  exact plan file bytes including any trailing newline.
- **Launch**, up to 16 MiB. Include `schema_version` 1, `settings_sha256`
  measured for this launch, unique `launch_id`, `mode` of `serial` or
  `concurrent`, and lists `attempts` and `events`.
- **Attempts**, one per request in plan order. Each contains an
  `attempt_id` unique across the experiment, observed `request_sha256`,
  `output_sha256`, positive `output_tokens` and `status` equal to `ok`
  for a complete single attempt. Record actual outputs separately from
  the scheduler trace. The same output digest must always have the same
  token count.
- **Events**, up to 65,536 in recorded order. Each includes `seq` starting
  at one without gaps, nondecreasing `t_ns` from one monotonic clock per
  launch and one of the three `kind` values below. Each batch ends after
  its members start. Keep the original scheduler order for tied readings.

| Event kind | Additional fields |
|---|---|
| `start` | `attempt_id`, `request_sha256`, `prompt_tokens`, `cached_tokens` from actual execution. |
| `batch` | `members`, an ordered list of objects with `attempt_id` and positive `tokens` processed in this call. Include optional `microbatches` as a list of member lists in internal scheduler order. |
| `finish` | `attempt_id`, `output_sha256` from the successful result. |

Record one member per participating sequence per group. A sequence may span
multiple internal partitions. Its per-partition counts must sum to its count
in the logical batch. Count successful calls only after they complete. Keep
setup work, including any explicit prefix seeding, separate and auditable.
Prompt prefill may use multiple chunks. After prefill each participation
feeds back exactly one generated token. The last sampled token is never fed
back. Total work per sequence must equal
`prompt_tokens - cached_tokens + output_tokens - 1`. This contract excludes
speculative or multi-token decode and full-prompt cache hits.
