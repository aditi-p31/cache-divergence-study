# Check whether a score change repeats

Use `llm-cachecheck-eval` with a binary task scorer and four recorded responses per question. The command reads a local CSV, makes no network requests and prints one aggregate JSON object. Python 3.8+ suffices. From this directory, `python3 evaluation.py` accepts the same arguments.

```sh
llm-cachecheck-eval paired.csv --expected 100 --min-hit-percent 90
```

Set the planned question count and cutoff **before** collecting responses. The default cutoff is 90% of planned questions with stable results and verified exposure. For a fully primed test, use 100. The [llama.cpp example](examples/llamacpp_eval.py) uses 100 and additionally requires nearly complete warm reuse. Older seven-column score exports lack repeats and cache counts. Summarize those with [scored_pairs.py](examples/scored_pairs.py).

## Collect comparable observations

1. Freeze the ordered question list, model and weights, build, template, decoding settings, generation limit and deterministic scorer. Record the configuration and run history privately. Hold everything except cache treatment fixed.
2. For each question collect **A1, B1, B2, A2**. A requests warm reuse, B requests recomputation. Establish the intended cache state independently for each observation. Exclude priming calls from the four grades. Prevent unrelated traffic from changing cache state.
3. Use the same complete input in all four observations. Keep truncated answers and grade them with the original rule. Missing answers, task errors and unknown finish reasons need investigation. Never substitute an incorrect grade for missing data.
4. Record one row per planned question, in order, with one-based `position` and `question_sha256` of the exact original UTF-8 question. For each run prefix the six fields below with `A1_`, `B1_`, `B2_` or `A2_`. Use lowercase hexadecimal SHA-256, UTF-8 CSV and a single header. The original wide `paired.csv` names are supported.

| Field | Required value |
|---|---|
| `prompt_sha256` | Hash of the full input including all turns, instructions and tools. Use rendered bytes when available. For structured messages use deterministic JSON and independently pin the server template. |
| `prompt_tokens` | Positive total input tokens before cache subtraction, typically `usage.prompt_tokens`. |
| `cached_tokens` | Explicit per-request cache-read count, e.g. `usage.prompt_tokens_details.cached_tokens`. A needs a positive count twice and B needs zero twice. Omitted token measurements must remain blank. |
| `answer_sha256` | Hash of the exact UTF-8 final answer before stripping or grading. |
| `finish` | `stop` or `max_tokens`. OpenAI-style `length` is normalized to `max_tokens`. |
| `correct` | The original binary task grade, `1` or `0`. |

The optional `--plan-sha256 HEX` checks question membership and order. Before collection, hash the ordered lowercase question hashes joined by one LF between consecutive values, with no trailing LF. Store that digest separately. With only `--expected`, the tool can check count, uniqueness and contiguous positions. It cannot detect an equal-sized substitution.

## Read the decision

| Exit | JSON status | Meaning |
|---|---|---|
| 0 | `no_repeatable_score_change` | Coverage passed and no score variation appeared. Text can still change. |
| 1 | `repeatable_score_change` | Coverage passed and at least one stable exposed question changed grade. |
| 2 | `invalid_input` | Check arguments, file access, schema, values, uniqueness or contradictory grades for the same answer and finish on a question. |
| 3 | `inconclusive` | Review `reasons`. Coverage, exposure, comparability or unresolved variation prevents a decision. |

Coverage takes precedence. Any count or supplied plan mismatch, unequal input hashes or prompt lengths within a question, missing telemetry or B reuse gives exit 3. So does falling below the cutoff, rounded up to a whole question. A stable exposed question requires matching inputs and total lengths, both warm hits, both cold misses and identical answer hash, finish and grade **within each arm**. With no confirmed flip, any unresolved grade variation also gives exit 3.

Report both `counts.replicated_A_only_correct` and `counts.replicated_B_only_correct` out of the planned count. Opposite flips can cancel in `delta_A_minus_B_percentage_points`, ordered A1−B1 then A2−B2. Per-run accuracies and deltas use every observed question. Counts may overlap. Inspect `repeat_disagreement`, `unresolved_score_change` and `replicated_with_truncation` before interpreting the totals. Inconclusive results are diagnostic only.

If all four runs contain only incorrect or only correct grades across the complete planned count, `warnings` includes `all_scores_zero` or `all_scores_one`. The exit code is unchanged. A floor or ceiling effect limits the ability to detect score changes. Audit the scorer against known examples and check the answer format and generation budget before interpreting a null result. Treat any revised protocol as a separate evaluation.

Version 1 JSON omits paths, hashes, identifiers and answer text. Keep the CSV private because hashes of likely inputs and short answers can be guessed. The importer checks recorded consistency. It cannot authenticate telemetry, verify actual run order, recover omitted scoring context, or establish causality or generality.

## Python adapter

With the installed package, build observations from private task records using the same field definitions.

```python
from llm_cachecheck import evaluation as ev

def make_row(position, question_sha256, records):
    # records maps each run name to a dict with the six fields above.
    observations = {name: ev.observation(**records[name]) for name in ev.RUNS}
    return ev.paired_row(position, question_sha256, observations)

# rows is a list of make_row(...) results.
ev.write_csv("paired.csv", rows)
report = ev.analyze(rows, expected=100, min_hit_percent=90)
```

The writer creates a new file exclusively with mode 0600 on POSIX, subject to the process umask. Pass `None` for an unavailable token count. For offline synthetic tests run `python3 -B -m unittest -v test_evaluation.py` in the source directory.

## Run a local numeric evaluation

This optional collector sends questions to a dedicated llama.cpp server on
`127.0.0.1`. Use a model that gives plain text responses and a server that
reports a model name, a system fingerprint, prompt lengths and cached counts.
Run one slot and disable the host prompt cache. The server may log the
questions. Use only data you are allowed to send to it.

```sh
llama-server -m model.gguf -np 1 -c 4096 --cache-ram 0 --host 127.0.0.1 --port 8080
```

In another terminal, from the `cachecheck/` directory, run the following.
Set `CACHECHECK_API_KEY` privately if the server requires it.

```sh
mkdir -p private
python3 examples/llamacpp_eval.py examples/numeric.jsonl --expected 2 \
    --worked --evidence private/paired.csv
python3 evaluation.py private/paired.csv --expected 2 --min-hit-percent 100
```

The first command that invokes Python makes 12 requests, writes a private CSV
and prints aggregate JSON. The second reads that CSV offline. With the
package installed, use `llm-cachecheck-collect` and `llm-cachecheck-eval`
in place of the two Python scripts. Use fresh paths for new evaluations.

Replace the two illustrative rows with your own UTF-8 JSON Lines file, one
object per item with unique nonempty `question` and numeric `answer` strings.
The reference may also end in `####` followed by the number, as in GSM8K.
Set `--expected` to the planned item count. The supplied examples only
exercise the integration.

- For each A observation the collector first requests one token from a cold
  start on the same prompt. It grades the following request with caching on.
  The two B observations use caching off. Each A must reuse at least the
  full prompt length minus one token. It takes six requests per item.
- Sampling uses temperature 0 and seed 42. By default the collector requests
  just a number with a 32-token budget. With `--worked` it asks for a short
  calculation with a 256-token budget. In worked mode it reads the suffix
  after the last `####`, or the entire answer if there is no marker.
  The scorer compares decimal values after allowing surrounding whitespace,
  optional dollar signs and correctly grouped thousands. Other nonempty
  answers receive zero. It never executes model output.
- Do not compare the two prompt formats as a cache experiment. Both the prompt
  and token budget change. Select one format up front and keep it fixed.
- The collector requires 100% stable exposure. It stops with exit 2 for an
  invalid input, failed prime, incomplete warm hit, changed serving identity,
  interrupted collection or write error. Check that the CSV was completed
  before reusing it. A completed measurement with a cold leak or missing
  cold counts is inconclusive. See the exit table above.
- To test an existing framework with its own task scorer, use the Python
  adapter above and retain the framework’s original grades. This collector
  tests a direct llama.cpp path. It cannot diagnose how another client
  forwards cache flags.
