# Matched pairs reference

Every option, field and limit. New here? Start with the [short guide](../CONTROLS.md).

Use this prospective test when a previous evaluation flagged a subset of probes.
Match each previously affected probe to one previously stable control. Run each
probe both with measured prefix reuse and with reuse disabled. Check whether
responses differ between conditions **and** how often each condition disagrees
with itself.

This test deliberately primes the cache before each measured hit. It changes the
serving history. To preserve an existing request order or use a global server
switch, see the [serial trial](../examples/serial_trial/README.md). For existing
passes without per-request counters, use the [stability report](STABILITY.md).

## Run the offline example

From the `cachecheck` source directory after installing this checkout, run

```sh
llm-cachecheck controls demo
llm-cachecheck controls schedule examples/controls/plan.json
llm-cachecheck controls check examples/controls/plan.json examples/controls/observations.jsonl
```

You can substitute `python3 controls.py` for the installed command. All three
commands work offline. The synthetic example has one matched pair. The affected
probe always gives one ranking with reuse and another without. The control gives
the same ranking throughout. Look for `matched_repeatable_splits.affected_only`
equal to 1. The self-test exits 0 and the direct check intentionally exits 1.

## Freeze the design before testing

1. Choose the probes from separate historical data. Match by task, output type,
   number of choices, approximate token length and prefix structure. Record the
   selection criteria and any exclusions. A targeted sample cannot estimate the
   overall frequency in the original population.
2. Freeze inputs, candidate order, chat template, parser, model and tokenizer
   revisions, server build, hardware, quantization, decoding parameters, seed,
   context length, batching and concurrency. Keep the two conditions identical
   except for the cache intervention. Record the cache configuration for each
   condition. Use a dedicated, idle server and one request at a time.
3. Write a private UTF-8 JSON [plan](../examples/controls/plan.json). Preserve an
   independent copy or digest before collection. Use the same pair list and
   schedule at each site. Keep one settings digest per site and analyze sites
   separately. Report any differences in environment or protocol.

| Plan field | Requirement |
|---|---|
| `schema_version` | Integer 1 |
| `blocks` | An even number from 2 to 128. Four allows each probe to see both condition orders in both positions within its pair. |
| `settings_sha256` | SHA-256 of the frozen fixed settings and serving identity, excluding the condition switch |
| `pairs` | Nonempty ordered list. Each object contains exactly `affected` and `control`. |
| Each probe | Unique opaque `id`, unique `request_sha256`, and either `candidates` for a full ranking or `labels` for a category. Both members of a pair use the same type and number of choices. |

Use lowercase hexadecimal SHA-256 digests. Define a consistent byte encoding,
for example UTF-8 JSON with compact separators, stable field order and no
nonfinite values. Hash the actual model input including messages, tools, choices
and generation parameters, omitting only the prespecified cache intervention
and transport metadata. Preserve order where it affects the rendered prompt.
Capture each row's digests from the observed request and verified serving
configuration. Copying fields from the plan cannot detect drift.

## Collect the scheduled rows in your own harness

`schedule` prints the exact order using one-based plan positions. Each pair
contributes two positions, affected then control. For the corresponding private
probe IDs, use the Python API with your loaded plan.

```python
from llm_cachecheck import controls

for block, probe_id, condition in controls.schedule(plan):
    print(block, probe_id, condition)  # Inspect locally. Keep IDs private.
```

Each probe gets one unscored prime and two scored requests per block. The
prime is always immediately before the on request. The order is either
`prime, on, off` or `off, prime, on`. It reverses between the members of a pair
and within each two-block cycle. The schedule also alternates which member goes
first and varies the starting condition across pairs. A trial requires
`6 × pairs × blocks` requests.

| Condition | Action | Required measured cached tokens | Outcome |
|---|---|---|---|
| `prime` | Start with an empty isolated cache, enable reuse and send the full request. | 0 | Omit |
| `on` | Resend the identical request immediately on the same worker with reuse enabled. | Positive | Required |
| `off` | Disable reuse, isolate from prior state and send the identical request. | 0 | Required |

Reset or isolate each prime and each off request using a verified backend
mechanism. Keep all other settings fixed. Disable response caches, retries,
background traffic and fallback routing. Validate the reported model identity,
fresh execution and successful, complete replies in the collector, including
each prime. Stop on a transport failure, mismatched serving identity or conflicting
counters. Preserve failed attempts separately and rerun a whole trial under a
new record. Never replace individual outcomes selectively.

Record one UTF-8 JSON object per line in actual chronological order, as in the
[synthetic observations](../examples/controls/observations.jsonl).

- Include `block`, `id` and `condition` from the schedule, plus `settings_sha256`
  and `request_sha256` from the collection checks.
- Include `response_id_sha256` from the unique response ID returned by the
  service. Do not generate a new ID locally to conceal a replayed reply.
- Use positive integer `prompt_tokens` for the full prompt and integer
  `cached_tokens` between 0 and that total. Use `null` for an unknown cache
  count. A missing reading cannot certify a cold request. Every request for a
  probe must have the same full prompt length.
- For `on` and `off` add exactly one of `"ranking":["B","A","C"]`,
  `"label":"accept"` or `"invalid":true`. Freeze parsing and tie rules in
  advance. Mark an unparseable response or unsupported tie invalid. A valid
  ranking must contain every declared candidate exactly once.

Each plan supports up to 20,000 pair-blocks, subject to the [stability
limits](STABILITY.md). The plan limit is 8 MiB and the observation limit is
128 MiB with at most 256 KiB per line. Duplicate JSON fields, extra fields and
floating-point counts are rejected.

## Interpret the report

Run `llm-cachecheck controls check PLAN.json OBSERVATIONS.jsonl` or use
`controls.analyze(plan, rows)` with decoded objects. The Python API raises
`ValueError` for malformed input. The CLI prints one JSON result.

| Exit | Status | Meaning |
|---|---|---|
| 0 | `stable` | Every verified probe agreed across conditions and repetitions. |
| 1 | `changed` | At least one probe differed within a condition or across conditions. Inspect both groups. |
| 2 | `inconclusive` or `invalid_input` | Incomplete data, unverified exposure or an input error. Group comparisons are withheld. |

- `groups.affected` and `groups.control` use the same metrics. `within.on` and
  `within.off` compare blocks in each condition separately. Their `all` totals
  count all unordered block pairs per probe. `first_vs_later` and `later_only`
  help identify early changes. A zero denominator has a `null` percentage.
- `across.all` compares on against off once per probe per block, with
  `on_first` and `off_first` subtotals. `changed_probes` counts distinct probes.
  `repeatable_splits` requires every on outcome to agree, every off outcome to
  agree and the two outcomes to differ. `matched_repeatable_splits` counts pairs
  in which that pattern occurred for either member, both or neither.
- `coverage.partial_on_hits` counts positive hits smaller than the full prompt.
  Positive reuse may include only a small shared prefix. Inspect token counts
  and prefix lengths locally before interpreting the result.

Treat pairwise comparisons as correlated measurements. Selection effects,
backend state and ordering may still explain a difference. The checker trusts
the collector's reported identity, order and counters. It cannot establish a
causal mechanism, authenticate logs or reproduce a historical run by itself.
Keep plans, identifiers, digests and raw observations private. Review aggregate
results for disclosure risk in small groups before sharing them.
