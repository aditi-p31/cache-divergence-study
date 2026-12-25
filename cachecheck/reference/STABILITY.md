# Repeated runs reference

Every option, field and limit. New here? Start with the [short guide](../STABILITY.md).

Use this offline check to answer two questions about an evaluation. How many
distinct items changed across passes? Did the changes involve the first pass,
or did they continue on later passes? A probe is one fixed evaluation item.
A pass is one run over the planned set of probes.

## Try the example

From `cachecheck/` in this checkout, run the following with Python 3.8 or newer.
No model, network access or additional packages are needed.

```sh
python3 stability.py demo
python3 stability.py check examples/stability/plan.json examples/stability/observations.jsonl --locations
```

After installing this checkout, use `llm-cachecheck stability` in place of
`python3 stability.py`. The installed `demo` works without the example files.
It exits 0 when it reproduces the synthetic change. The second command
**intentionally exits 1** and prints the actual check result.

The [plan](../examples/stability/plan.json) and [observations](../examples/stability/observations.jsonl)
contain four passes. The search ranking changes after the first pass, even
though its top candidate stays the same. The routing label changes only on
pass three. Both probes changed. Together they account for six disagreements
in twelve pair comparisons. Four of six pairs involving the first pass differ,
and two of six pairs among later passes differ.

## Prepare your own data

1. Freeze the probe list, outcomes and number of passes before collecting
   results. Save the original schedule and scorer version privately. For
   historical data, derive the plan from the intended workload so that a
   probe absent from every result file remains visible.
2. Assign short, opaque IDs. Keep prompts, actual candidate text and the ID
   mapping outside the export. Give each candidate a persistent ID even if
   its position in the input changes.
3. Use one plan and results file per evaluation condition. Preserve pass
   numbers from execution order. Avoid renumbering runs when an export is
   missing or a grader failed. Keep the prompt, model, settings and scoring
   rule fixed if you want to measure repeatability.
4. Check the exact planned files locally. Archive the files and tool version
   alongside the report. Existing logs cannot establish whether a reused ID
   represents the same underlying request across passes.

A plan is one UTF-8 JSON object. Each probe declares a set of candidates
for a complete ordering, possible labels for a single decision, or exact saved text.

```json
{
  "passes": 3,
  "probes": [
    {"id": "p1", "candidates": ["a", "b", "c"]},
    {"id": "p2", "labels": ["accept", "defer"]}
  ]
}
```

The observations file is UTF-8 JSON Lines, one object for each probe and pass.
Rows may arrive in any order. This example includes a failed grade.

```jsonl
{"id":"p1","pass":1,"ranking":["b","c","a"]}
{"id":"p1","pass":2,"ranking":["b","a","c"]}
{"id":"p1","pass":3,"ranking":["b","a","c"]}
{"id":"p2","pass":1,"label":"accept"}
{"id":"p2","pass":2,"invalid":true}
{"id":"p2","pass":3,"label":"defer"}
```

- A `ranking` contains each planned candidate exactly once, in the order
  returned. Any difference in the order counts as one disagreement. The
  comparison gives every position equal weight. For a winner-only analysis,
  declare a `labels` domain and export the winner as a `label`.
- A `label` must match one of the planned strings exactly. IDs, candidates
  and labels are case-sensitive and compared without Unicode normalization.
- Use `"invalid":true` alone alongside the ID and pass for a known failure,
  such as an unparseable prediction, partial ranking or unsupported tie.
  Omit a cell only when its observation is missing. Both cases block a
  complete verdict. Keep validity rules fixed throughout the analysis.
- Pass numbers are integers starting at one. Duplicate keys, duplicate
  observations, unknown IDs, extra fields, tied or partial rankings supplied
  as complete, and undeclared labels cause an input error. A blank line
  also fails validation.

## Saved text

Declare `{"id":"p1","text":true}` for exact comparison of free-form replies. Send a row
like `{"id":"p1","pass":1,"text":"Open at 9."}` for each completed response.
A plan may mix text, label and ranking probes. Each probe has exactly one kind.
This option only applies to `stability check` and its Python functions.

- Compare decoded strings verbatim. Escaped and literal spellings of the same Unicode
  character compare equal. Case, spaces, line endings and Unicode normalization matter.
  A wording change can preserve the meaning. Use a separately defined label or ranking
  when you need agreement on a decision.
- An empty or whitespace-only string counts as invalid. Null, non-string values and broken
  Unicode are input errors. A nonempty partial reply can look valid. Export a known
  failure as `{"id":"p1","pass":1,"invalid":true}` and omit only missing observations.
- Each pass must use the same item IDs, extraction method and settings. To check variation
  across restarts, use one pass per restart. Do not combine builds in a repeatability
  measurement. Compare each build with itself first. A fixed build may still vary between
  starts, and shared state can make two starts look stable.
- Keep the raw observations local. The checker reads them in memory, prints aggregate
  counts and can show one-based positions and equality groups. It never needs a remote
  endpoint. A report alone cannot tell you whether a reply was correct or why it changed.
  For an example see [three saved replies](../STABILITY.md#check-saved-text-directly).

## Read the report

```sh
llm-cachecheck stability check plan.json observations.jsonl
```

The command emits one JSON object with a schema version, tool version,
status and exit code. For automated use require a parseable report, a known
schema version and a matching process exit code. Treat interrupted checks
or missing reports as failures.

| Exit | Status | Meaning |
| --- | --- | --- |
| 0 | `stable` | Every planned outcome was valid and each probe repeated exactly. |
| 1 | `changed` | Coverage was complete and at least one probe changed. |
| 2 | `inconclusive` | At least one cell was missing or explicitly invalid. Inspect `coverage` and `reasons`. |
| 2 | `invalid_input` | Check the format, files, limits and arguments. No comparisons are returned. |

**Coverage comes first.** Only probes with a valid outcome in every pass
contribute to any comparison, even when two particular passes are complete.
This keeps the cohort fixed across pairs. An incomplete run can still show
changes among its complete probes. In the three-pass example above, only
`p1` contributes. It changes in two of three comparisons, and the overall
result is inconclusive because the grade for `p2` failed once.

- `coverage` reports planned and complete probes, expected, observed, valid,
  invalid and missing cells, and counts for each pass. Observed cells include
  explicit failures.
- `changed_probes` counts distinct complete probes whose outcomes varied.
  Divide by `coverage.complete_probes` for the share affected, if any probes
  were complete.
- `patterns` partitions the complete probes. With two passes an unequal pair
  is a `two_pass_change`. With at least three passes, `first_only` means the
  first outcome differs and all later outcomes agree. A single exceptional
  later pass is a `later_outlier`. The other categories are `stable` and
  `other` for more complex changes.
- `comparisons.by_pair` has one entry per unordered pair of passes.
  With *m* complete probes over *n* passes, `all` has *m × n × (n − 1) / 2*
  comparisons. Of these, `first_vs_later` has *m × (n − 1)*. The rest belong
  to `later_only`. Each entry reports disagreements, total and percent.
  A zero denominator gives a JSON `null` percent, including `later_only`
  with just two passes.
- `--locations` adds the one-based plan position of each changed or
  incomplete probe. For changed probes, `groups` assigns a new integer to
  each distinct outcome in order of first appearance. For example,
  `[1,2,1]` means the middle pass differed. The numbers have meaning only
  within that probe. Incomplete probes list their invalid and missing passes.
  Keep this optional detail private. Even aggregates for small cohorts may
  reveal information.

Pass pairs for one probe reuse observations. Treat their percentages as
descriptive. For example, a single exceptional pass produces *n − 1*
disagreements for that probe. Stability alone establishes neither correctness
nor the cause of a change. A first-pass pattern can motivate a controlled
experiment with fixed settings and per-request cache telemetry. For a
follow-up, see the [matched, primed comparison](CONTROLS.md) or the
[serial trial](../examples/serial_trial/README.md) for servers with a global
cache switch and a fixed request order. Each uses its own collection plan.

## How much could missing results matter?

```sh
llm-cachecheck stability check plan.json observations.jsonl --change-range
```

This adds `change_range`, using **all planned probes** as the denominator. A probe
counts as changed if two or more of its passes disagree. This is a different
question from the pairwise disagreement rate in `comparisons`.

Suppose five sessions each have five planned verdicts. Three sessions finished,
and one of those changed verdict. Two other sessions have four matching verdicts
and a failed fifth call. One to three of the five sessions could show a change
if those two calls had returned valid verdicts. The range is 20% to 60%.
The complete observations still give one changed session out of three complete
sessions. Neither statistic turns a failed call into a valid verdict.

- `incomplete_with_observed_change` counts incomplete probes that already have
  two different valid outcomes. Adding more passes cannot undo those differences.
- `minimum_changed` adds that count to `changed_probes`. `maximum_changed` also
  counts every `unresolved_probes` case, including probes with no valid answers.
- `minimum_percent` and `maximum_percent` use `planned_probes`, rounded to six
  decimal places. Use the integer counts when applying a threshold.

These bounds assume each missing or invalid cell could take any outcome in its
declared domain while the observed valid cells stay fixed. They do not predict
a rerun or give a confidence interval. Gaps keep the status `inconclusive` and
exit code 2 even when both bounds match. The existing coverage, comparisons,
locations and patterns stay unchanged. A malformed row still stops the check.

## Python interface

```python
from llm_cachecheck import stability

try:
    report = stability.check("plan.json", "observations.jsonl")
except (stability.InvalidInput, OSError):
    raise SystemExit(2)
print(report["status"], report["changed_probes"])
raise SystemExit(report["exit_code"])
```

For an in-memory adapter use `stability.analyze(plan, rows, locations=False)`
with a decoded plan and an iterable of decoded row dictionaries. Both functions
return report dictionaries and accept `change_range=True`. Malformed inputs raise `InvalidInput`. The file
reader can also raise `OSError`. Use `check` for the strict file and duplicate
JSON key checks. A regular JSON decoder can discard duplicate keys before
the in-memory adapter sees them.

## Limits

- Choose 2–128 passes, 1–50,000 probes, and 2–1,024 unique choices per label or ranking probe.
  Each ID, label and candidate must contain 1–128 printable characters with
  no leading or trailing whitespace.
- A plan can specify up to one million cells and ten million pair comparisons
  across all planned probes. The storage budget is five million entries.
  Count passes times candidate count per ranking probe and the larger of
  passes and label count per categorical probe. Each text probe counts one entry
  per pass. The Python API limits UTF-8 text to 256 KiB per reply and 128 MiB
  across the call. File limits include JSON syntax and line endings.
- Use regular files up to 8 MiB for the plan and 128 MiB for observations.
  Each observation line, including its line ending, may use up to 256 KiB.
