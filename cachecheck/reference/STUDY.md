# Study reference

Every option, field and limit. New here? Start with the [short guide](../STUDY.md).

Use `llm-cachecheck study` to examine one or two [serial trials](../examples/serial_trial/README.md)
offline. Each trial has a frozen plan and two logs, one with prefix caching
enabled and one with it disabled. Only aggregate results go to standard output.
The command makes no model requests. It does not change the existing
`llm-cachecheck serial check` decision.

## Try the recorded example

```sh
llm-cachecheck study demo
```

From the `cachecheck/` source directory use `python3 study.py demo`.
This rechecks the first two same-order runs of the [price example](../examples/serial_trial/observed.jsonl).
Each run used two invented questions over four passes in each condition.
In each run, three of eight paired rankings changed and **zero winners changed**.
The set of two leading candidates changed three times. All answers were
incorrect against the reference order, including the stable ones.

The demo exits 0 when it reproduces that result. Its nested `report.exit_code`
is 1. These were repeated runs on the same setup. The numbers illustrate how
to read the output. They do not estimate performance on other workloads.

## Define the question before collecting data

1. Select the probes, matched controls, order, parser, settings, passes and
   number of session pairs. Decide whether an exact order, the first result,
   or membership in a shortlist affects the application. Decide how much
   cache reuse the experiment requires. Save the choices before collection.
2. Optionally freeze **one correct answer for every probe**. For a ranking,
   use a complete ordered list of candidate IDs. For a routing decision, use
   a single permitted label. Do not invent an order for a task with ties
   or no ground truth. Omit the key and report repeatability alone.
3. Use the [serial collection instructions](../examples/serial_trial/README.md).
   Keep the exact plan and key digests separately from the data. For example,
   `shasum -a 256 frozen.json answers.json` prints both digests on macOS.
   On Linux use `sha256sum`. Record each lowercase 64-character digest before
   the run and supply it from that record during analysis.

For new scored trials, use `serial prepare` with `--answers answers.json`
to validate the key before sending requests. It prints the exact file digests
and freezes the answer mapping in the plan. A study of that plan requires the
key, even when comparing two sites. Changing an answer and recomputing the
file digest cannot substitute a new mapping. A retrospective key for an
unscored plan is exploratory. Record when and how it was selected.

The key is a UTF-8 JSON object up to 8 MiB. The price example uses this key.

```json
{"a1":["B","C","A"],"c1":["B","A","C"]}
```

## Inspect a single run

```sh
llm-cachecheck study check frozen.json enabled.jsonl disabled.jsonl \
  --plan-sha256 "$PLAN_SHA256" --answers answers.json --answers-sha256 "$ANSWERS_SHA256" \
  --top-k 2 --min-reuse-percent 70
```

The flags in this example are optional. Supply `--answers`
and `--answers-sha256` together. A plan digest verifies exact file bytes,
including whitespace. Without one, `plans_pinned` is false. Version 2 serial
logs still identify the plan they came from and the session for each arm.
Version 1 logs lack these bindings and carry a warning. Each option may be
supplied only once.

Read `sites.left.metrics` for this run. Each metric compares enabled and
disabled responses at the **same probe and pass**. A plan with both rankings
and labels gives separate denominators.

| Metric | What counts as a disagreement |
| --- | --- |
| `ranking` | Any difference in the complete ordering |
| `winner` | The first candidate changed |
| `top_k` | A candidate entered or left the first K, ignoring order within the set |
| `label` | The selected category changed |

Use `--top-k` only for plans containing rankings. K must fit every ranking.
At K equal to the full list length the set always agrees. A reordered
shortlist can change the winner even when membership stays fixed.

- `total` is the number of probe-pass comparisons. `changed_probes` counts
  distinct probes with any cross-condition difference. The two
  `within_*_changed_probes` fields count probes that varied across passes
  within one condition.
- With a key, each metric's `quality` section counts correct outcomes per
  condition. `on_losses` counts correct disabled answers that became wrong
  when enabled. `on_gains` counts the reverse. Read both even if the total
  number correct stayed flat. `both_correct` and `neither_correct` complete
  the four-way breakdown. Full order, winner and shortlist use the same key
  at different levels of detail.
- `reuse_by_pass.on` and `.off` show requests, hits, cached and prompt tokens.
  `token_percent` is total cached tokens divided by total prompt tokens, as
  a percentage. `min_percent` describes the least reuse on any single request.
  A first-pass hit on a later probe can reflect a shared prefix.
- `--min-reuse-percent` sets an integer floor from 1 through 100 for **each**
  enabled request after pass one. The example's 70 is illustrative. Account
  for block rounding and the intended prefix in your own design. The check
  uses integer counts before rounding. One shortfall makes the study
  inconclusive. Inspect `detail.reuse_by_pass.on` for `below_minimum`.
  Omitting the floor keeps the serial requirement of positive reuse on
  every later enabled request. Disabled requests must always report zero.

## Compare two runs or sites

Only combine files in an environment authorized to hold both trials. Keep
plans, keys and logs private. Digests, short labels and small groups can
reveal inputs. A pair of aggregate reports cannot establish whether the
same probes changed.

```sh
llm-cachecheck study compare site-a/frozen.json site-a/on.jsonl site-a/off.jsonl \
  site-b/frozen.json site-b/on.jsonl site-b/off.jsonl \
  --plan-sha256 "$A_SHA256" --other-plan-sha256 "$B_SHA256" --top-k 2
```

The example above uses plans without a frozen key. If both sites froze one,
also pass `--answers answers.json --answers-sha256 "$ANSWERS_SHA256"`.
Plan digests must be supplied together or omitted together. Both sites must
use the same plan schema, probe schedule, pass count, pair assignments,
request hashes, frozen answer mapping and candidate or label lists. Only the settings digest and
trial ID can differ. Use the same parser and meaning of candidate IDs.
Review differences in builds, hardware, templates and collection settings
before interpretation. The software cannot verify those choices across
sites. Duplicate response or session IDs across trials block comparison.
A shared trial ID triggers a warning. Distinct IDs cannot establish independence.

### Check that the inputs are comparable

Both sites can report the same overall reuse while different probes hit the
cache. Inspect `comparison.input_coverage` before interpreting agreement.
The denominator `probes` counts each distinct probe once across both groups.

| Field | What to check |
| --- | --- |
| `prompt_length_mismatches` | Number of probes with different prompt token counts between sites |
| `first_pass_exposure_mismatches` | Number that had zero cached tokens at one site and a positive count at the other on their first enabled request |
| `fingerprint` | `match`, `different`, or `unknown` if either site lacks a serving fingerprint |
| `required` | Whether these checks were required for a verdict |

By default these differences or missing fingerprints produce `cross_site_*`
warnings. The outcome comparison remains available, even for deployments
whose serving builds differ. For a replication that requires these checks,
append `--require-matched-inputs` to the `compare` command above. The Python
equivalent is `study.analyze(plan, on, off, other=(plan_b, on_b, off_b), require_matched_inputs=True)`.
If either mismatch count is positive or the fingerprint is different or
unknown, this mode exits 2 and returns reasons and `detail.input_coverage`.
It withholds the outcome comparison. Each trial must first pass its own
evidence checks.

The first-pass check treats 1 and 75 cached tokens as two hits. Use
`--min-reuse-percent` separately to set a floor for later passes.

### Require the same measured reuse on every request

For a replication where both sites should reuse the same number of tokens
on each request, choose `--require-matched-cache-counts` before collecting
data. This development option includes all `--require-matched-inputs`
checks. In Python, pass `require_matched_cache_counts=True` to
`study.analyze` with `other`.

```sh
llm-cachecheck study compare site-a/frozen.json site-a/on.jsonl site-a/off.jsonl \
  site-b/frozen.json site-b/on.jsonl site-b/off.jsonl \
  --plan-sha256 "$A_SHA256" --other-plan-sha256 "$B_SHA256" \
  --require-matched-cache-counts
```

CacheCheck compares integer counts by probe and pass, including the first
pass. For example, if two probes reuse 60 and 80 tokens on pass two at
one site and 80 and 60 at the other, both sites report 140 tokens. The
comparison finds two mismatches and exits 2 with
`cross_site_cache_count_changed`. It withholds all outcome comparisons.

Read `comparison.input_coverage.cache_counts` after a successful match,
or `detail.input_coverage.cache_counts` for a cross-site mismatch.
`enabled_requests` counts paired enabled requests. `mismatched_requests`
counts differing positions and `mismatched_probes` counts the distinct
probes involved. `mismatches_by_pass` begins with pass one.
`first_pass_hits` gives the number of enabled requests with positive reuse
on pass one at each site. The first request must be cold. Later probes on
pass one may reuse a shared prefix if the counts agree across sites.
Disabled requests must all report zero. Missing readings or invalid trials
stop the study before any cross-site check.

Matching counts, lengths and reported fingerprints cannot establish identical
token sequences, cache contents or effective server configuration. The
settings digests may differ. Review `comparison.settings_differ` when
interpreting results.

### Read outcome agreement

The result keeps `sites.left` and `sites.right` separate. In
`comparison.groups.affected` and `.control`, overlap counts refer to the
same probes in each trial. They use complete rankings or labels.

- `any_change` counts variation within or between conditions.
  `on_off_split` requires a same-pass difference between conditions.
  For shared splits, `same_sequences` requires all enabled and disabled
  outcomes to match across sites. `reversed_sequences` means exchanging
  enabled and disabled would make the sequences match.
- `cross_site_changed_probes` compares each condition across sites. Two
  individually stable sites can consistently return different answers.
- `first_only` requires a different first enabled outcome, identical later
  enabled outcomes, and a stable disabled sequence. It is null for two
  passes. For probes with the pattern at both sites, `same_transition`,
  `reversed_transition` and `other_transition` distinguish the actual
  first-to-later outcomes. `same_transition_and_off` also requires the
  disabled outcome to agree across sites. The `_cold_first` subset additionally
  requires measured zero reuse for the first enabled request at both sites.
- `matched_same_transition_and_off` counts matched **pairs** where that same
  transition and disabled outcome recurred for the affected member only,
  the control only, both or neither. Count independent units according to
  the sampling design. Pass pairs share probes and are descriptive.

## Make a decision

| Exit | Meaning |
| --- | --- |
| 0 | `stable`. All completed outcomes agree for each probe. If scored, every outcome matches the key. |
| 1 | `changed` for any exact difference within or between conditions or sites. `incorrect` when outcomes are stable but at least one differs from the key. |
| 2 | `inconclusive`. Check inputs, evidence coverage, identity, reuse and plan compatibility. No study comparison is available. |

Read the top-level `quality` independently of `status`. It can be
`correct`, `errors` or `unscored`. Without a key, stability gives no
correctness assurance. An observed difference cannot identify its cause.

For automation, hold on a missing report, unexpected schema or version,
process/report disagreement, exit 2, or missing evidence required by your
policy. Retain the original decision. A search team might separately
require zero winner losses and send lower-rank changes for review. A router
might require exact label correctness. Apply those predefined rules only
to a complete, scored report. Never convert a failed evidence check into
a pass by changing K, dropping probes or lowering the reuse floor.
