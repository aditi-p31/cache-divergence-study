# Compare serial passes with prefix caching on and off

Use this trial when the cache switch applies to an entire server. Each condition
runs in its own fresh process, with the same requests in the same order for
every pass. There is no priming call within a session. For deliberate
per-probe priming, use the separate [matched test](../../CONTROLS.md).

The question is whether a first-pass change recurs on the selected probes,
how often it occurs on similar controls, and what the server actually reused.
Keep stable outcomes, differences, exclusions and inconclusive sessions in
the record. Selecting previously unusual probes cannot estimate a population
rate. Testing a subset changes the preceding cache history.

## Start with the installed commands

In a fresh virtual environment, run `python3 -m pip install ./cachecheck`
from the repository root to use this checkout. The following commands work
outside the checkout once installed. Everything here runs offline except
`collect`. Protect this directory as you would the original requests.

```sh
umask 077
llm-cachecheck serial init trial --example prices --passes 5
cd trial
```

Choose one starter at a time. Each creates `job.json` and `answers.json`.

| Example | Question | Reference |
| --- | --- | --- |
| `prices` | Are offers ordered from cheapest to most expensive? | Exact numeric order |
| `routing` | Which team should receive a ticket? | A for billing, B for delivery, C for returns |
| `search` | Which account article should be shown first, and which two make the shortlist? | Illustrative editorial ordering |

These are invented examples. The group names do not assert prior failures.
Replace `local-model` in both requests with the served model name. Record the
actual build, model revision and other fixed settings in `job.json`. Review
the key independently. Omit the answer options throughout if a unique answer
is unavailable. For example, two equally irrelevant documents can tie.
Do not infer a quality score from an arbitrary tie break.

```sh
llm-cachecheck serial prepare job.json frozen.json --answers answers.json
```

Save the reported `plan_sha256` and `answers_sha256` outside the data directory
before collection. Set `PLAN_SHA256` and `ANSWERS_SHA256` to those exact hex
values in your shell. Each preparation starts a new trial. Keep this one plan
for both conditions. The checker validates roles, order, choices and pass count.
The optional key is checked against every probe before a plan is written.

```sh
llm-cachecheck serial validate frozen.json --plan-sha256 "$PLAN_SHA256"
```

### Check the private job before reserving a server

From the trial directory, check the version 2 plan against the actual job
offline. The optional `--job` flag is available in this checkout. If you
use the 0.7.0 package, only the plan check above is available.

```sh
llm-cachecheck serial validate frozen.json --job job.json --plan-sha256 "$PLAN_SHA256"
```

Require exit 0 and `job_verified: true`. This checks the requests, settings,
probe roles, choices, order and passes against the plan. The answer file
is separate. Use `study` with both answer options to check it.

Version 2 preparation, collection and validation with `--job` require a
distinct ordered message history for every probe. A shared prefix is fine.
Changing only the seed, token limit, decoding defaults or object key order
cannot turn the same chat into a control. The check also ignores empty
assistant defaults such as `"refusal": null` and the spelling of generated
tool call IDs. It keeps the call order, argument strings and links between
calls and results. The actual request and its digest retain all fields and
their order. If you get `duplicate_request`, select a
different control. If you get `plan_changed`, recover the original job or
prepare a new trial and collect both conditions again. Without `--job`, the
plan contains only request digests and cannot reveal equivalent histories.

### Collect both conditions

First [verify the counters](../../DOCTOR.md). Then start a **fresh, isolated**
server with prefix caching enabled and verify its settings. Set the local
port below to the actual port. The command sends the job in order, one request
at a time, with no retries or proxy. It cannot change your server settings.

```sh
llm-cachecheck serial collect job.json frozen.json on http://127.0.0.1:8000/v1 enabled.jsonl --plan-sha256 "$PLAN_SHA256"
```

Stop that process. Start another fresh process with caching disabled and
the remaining settings unchanged. Verify them before continuing.

```sh
llm-cachecheck serial collect job.json frozen.json off http://127.0.0.1:8000/v1 disabled.jsonl --plan-sha256 "$PLAN_SHA256"
llm-cachecheck serial check frozen.json enabled.jsonl disabled.jsonl --plan-sha256 "$PLAN_SHA256"
```

The serial result measures stability. Run [study](../../STUDY.md) for the
scored decision, even when the serial result is stable. The following
example evaluates a price or search shortlist. Omit `--top-k 2` for routing.

```sh
llm-cachecheck study check frozen.json enabled.jsonl disabled.jsonl \
  --plan-sha256 "$PLAN_SHA256" --answers answers.json --answers-sha256 "$ANSWERS_SHA256" --top-k 2
```

For study, exit 0 means agreement and, when scored, correct answers. Exit 1
means a difference or incorrect answer warrants review. Exit 2 withholds
the verdict. Keep invalid replies and failed attempts. Rerun a failed session
on a fresh server with a new output file. Never splice in a replacement row.

## Rehearse offline

This section exercises the original version 1 example.

Use a private directory. Install this checkout with `python3 -m pip install ./cachecheck`
from the repository root, then change to this directory. With a portable kit,
install the included wheel and use the copied example directory. The test
exercises collection, comparison and error handling with invented replies.
The example [job](job.json) contains no study data.

```sh
umask 077
python3 -IB test_collect.py
python3 -IB collect.py prepare job.json trial-plan.json
llm-cachecheck-serial validate trial-plan.json
```

Preparing a plan and running the tests send no requests. Keep every job,
plan, log and client-side trace private. Use the example collector from the
same revision as the installed package. It refuses to overwrite files and creates
owner-only output on POSIX. Use a protected directory on every platform.

The example checks repeatability. The correct rankings by price are
`["B","C","A"]` and `["B","A","C"]`. A model can return two incorrect but
well-formed rankings identically on every pass and still be stable.

## Recorded example

```sh
llm-cachecheck-serial demo
```

This command reanalyzes the [recorded rankings and counters](observed.jsonl)
from eight fresh local server launches. It exits 0 when it reproduces the
expected differences. There were two invented price questions, four passes,
two cache settings and two probe orders. Each pair of settings ran twice
with the launch order reversed. No requests are sent by this demo.

| Position of probe a1 | Enabled ranks on passes 1–4 | Disabled ranks on passes 1–4 | Same-pass disagreements |
|---|---|---|---|
| First | ACB, ABC, ABC, ABC | ACB, ACB, ACB, ACB | 3 of 4 |
| Second | ABC, ABC, ABC, ABC | ACB, ACB, ACB, ACB | 4 of 4 |

Both launch orders reproduced the table. Probe c1 always returned ACB.
Each prompt used 73 tokens. In each enabled session only the first request
had zero cached tokens. The remaining seven reused 55 each. Every disabled
request reported zero. A first-pass change disappeared after reordering,
while the enabled and disabled rankings for a1 still differed. Checking
within-session stability alone would miss that split. All the rankings were
incorrect for this price task.

This was an exploratory test by the tool author. The example groups are
illustrative. Earlier prompt wording produced malformed answers. The
published prompts include an example of the required JSON format. The
two cases do not estimate frequency or replicate anyone else's study.

To repeat the run, use the [example job](job.json) with model alias
`qwen-test` in both requests. Set the job settings in this field order.

```json
{"server_build":"b12138","model_revision":"qwen2.5-coder-0.5b-q4km","parser":"json-list-or-exact-label-v1","cpu_threads":3}
```

The original CPU was an Apple M2. The local Qwen2.5-Coder 0.5B Instruct
Q4_K_M model file had SHA-256
`20693aeb02c63304e263a72453b6ab89e1c700a87c6948cac523ac1e6f7cade0`.
The llama.cpp server used build b12138. Set `MODEL` to the local model
path and `PORT` to a free port. Use a dedicated process for each launch.

```sh
llama-server -m "$MODEL" -a qwen-test --host 127.0.0.1 --port "$PORT" --offline \
  -np 1 -c 2048 -t 3 -ngl 0 --device none --no-op-offload --fit off \
  --no-warmup --cache-ram 0 --cache-prompt
```

Change only the final switch to `--no-cache-prompt` for disabled runs.
Use the collection commands below. Repeat with the job's `order` reversed,
freezing a separate plan. Outputs can vary across builds or hardware.
The archived file contains four consecutive groups of 17 lines. Each group
contains the plan, eight enabled rows and eight disabled rows in collection
order within each arm. The first two groups start with a1, the last two
with c1. In each pair the second group launched the disabled server first.
The file contains parsed outcomes and metadata. Raw model text is excluded.

## Freeze the design before looking at new results

1. Select one historically affected probe and one historically stable control
   per pair. Match task, candidate count, input length and shared-prefix
   structure. Record the matching rule before collecting new results.
2. Keep the original requests and ranking parser. For a subset, preserve the
   original relative order. For a direct reproduction, preserve the entire
   original workload and context, including other requests. This collector
   implements the selected subset only.
3. Keep model revision, engine build, accelerator, precision, tokenizer,
   template, decoding, batch policy, context limit and concurrency fixed within
   a site. Save the effective startup configuration and independent request
   log at each launch. Document cross-site differences separately.
4. Choose a pass count from 2 to 128. First-only patterns require at least
   three passes. Use one request at a time with no other traffic. Launch a
   fresh server for each condition. Repeat the pair with the launch order
   reversed to check for startup or order effects. Use separate files for
   each pair of sessions. Analyze them separately.
5. Agree on a decision rule and on the data that may leave each site. A useful
   primary count is probes with a different first ranking and identical later
   rankings when enabled, while all disabled rankings agree. Compare that
   count between the two groups and report how many probes began at a
   measured zero. Do not treat pairs of passes as independent trials.

## Verify the counters first

Use a disposable, sufficiently long request. On a fresh enabled server send
it twice in sequence. On a fresh disabled server send it once. Save the
original UTF-8 OpenAI-style chat request and three **raw** nonstreaming JSON
responses before any SDK adds defaults. Independently verify request identity
and launch flags. A response alone cannot verify which request was sent.

```sh
llm-cachecheck-serial preflight request.json first.json repeat.json disabled.json
```

Require measured zero, positive reuse, measured zero, three distinct response
IDs, stable model identity, matching prompt lengths and consistent token
counts. Supported fields are `usage.prompt_tokens_details.cached_tokens`
and `timings.cache_n`. When both appear they must agree. A missing count
stops this workflow. Start new processes for the actual measurements.

**vLLM 0.11.0 caveat.** In that version the
[chat response code](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/entrypoints/openai/serving_chat.py)
only includes these details when the count is truthy, even with
[`--enable-prompt-tokens-details`](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/entrypoints/openai/cli_args.py).
An absent field remains unknown. Use a reviewed per-request engine log
that preserves measured zeros, or a separately identified instrumented
build that emits explicit counts. Apply the same instrumentation to both
conditions and document it. If you cannot verify exposure, use the
[descriptive stability analysis](../../STABILITY.md) alone.

For a disposable research build of the exact upstream version, see the
[nonstreaming counter check](VLLM_011.md). This is a source-level recipe.
Verify it on your actual hardware before collecting data.

## Collect on an isolated local server

These steps reproduce the version 1 workflow. For a new trial, use the
[installed commands](#start-with-the-installed-commands) above.

Copy the example to `private-job.json`. Replace both prompts, the served model
name, settings and IDs. Use a unique opaque ID and a distinct request for each
probe. Set `order` to a permutation of all IDs. Provide one request body per ID.
Use complete `candidates` arrays for rankings or `labels` for categorical
outcomes. Pair members must use the same type and number of choices.

Both collectors accept greedy chat with an explicit token limit and
optional `chat_template_kwargs` containing only a boolean `enable_thinking`.
They expect a JSON array of candidate IDs or a single label, trimming only
outer whitespace. They preserve the original request. If your scorer has a
different parser, use your own runner below. Never change the prompt or
silently repair an invalid answer to fit this example.

```sh
python3 -IB collect.py prepare private-job.json frozen.json
llm-cachecheck-serial validate frozen.json
```

Launch the enabled server yourself. Check its effective flags. Substitute
its numeric loopback address and port. Only `collect` makes HTTP requests.
It cannot toggle caching, start a server or prove which process is listening.
The arm name is the operator's declaration. Use a trusted local endpoint
without proxying or external tools. No API key, retry or redirect is used.

```sh
python3 -IB collect.py collect private-job.json frozen.json on http://127.0.0.1:8000/v1 enabled.jsonl
```

Stop that dedicated server. Start a fresh one with caching disabled, changing
only the cache policy. Inspect the actual settings again.

```sh
python3 -IB collect.py collect private-job.json frozen.json off http://127.0.0.1:8000/v1 disabled.jsonl
llm-cachecheck-serial check frozen.json enabled.jsonl disabled.jsonl
```

If collection fails, keep the failed attempt and restart that session with a
new output path. No automatic retries or replacement rows. The settings hash
checks the declared job. Only the operator can verify the real configuration.
A positive count may cover a shared system prefix alone. Review the per-request
counts, including the first pass, in the private JSONL files.

## Use your own runner

Use the same plan and order. Call the adapter with the actual request,
response, effective fixed settings and your original scorer's result. Log
each row immediately as one UTF-8 JSON object on a separate line. Each session
has its own file. The collector and checker are separate so an existing
harness can keep control of scheduling and parsing.

```python
from llm_cachecheck import serial_trial

# For a version 2 plan, run this ONCE per fresh process, before requests.
# Keep these fields with that launch, even when parsing replies later.
fields = serial_trial.start_session("frozen.json", plan_sha256=trusted_plan_sha256)

# For each observation from this launch
row = serial_trial.from_chat(
    probe_id=key, pass_number=pass_number, condition=condition,
    settings=fixed_settings, request=original_body, response=raw_reply,
    outcome={"ranking": ordered_ids}, **fields,
)
```

Alternatively pass `{"label": value}` or `{"invalid": True}`. For other backends,
follow the row format below and validate completion and truncation upstream.
Record independent measured values, never fill an unknown count with zero.

- A plan has `schema_version`, `passes`, `order`, `settings_sha256` and
  [matched pairs](../../CONTROLS.md). The two groups are `affected` and
  `control`. Use `serial_trial.digest(obj)` for the settings, each chat request,
  each response ID and serving fingerprint. It hashes compact UTF-8 JSON with
  field order preserved. Exclude the server launch switch from fixed settings.
- Version 2 adds a random `trial_id` and optionally `answer_map_sha256` for
  the validated key in sorted probe ID order. Every row has a matching
  `plan_sha256` and a `session_id` unique to its arm. Preserve the generated plan
  bytes, including the final newline. A separately stored digest checks the
  exact file. The row digest uses compact JSON in field order plus a newline.
  IDs help detect mixing, without authenticating an operator or proving a
  server restart. For version 1, skip `start_session` and use `fields = {}`.
- Each row has `id`, one-based `pass`, `condition` (`on` or `off`),
  `settings_sha256`, `request_sha256`, `response_id_sha256`, `fingerprint_sha256`,
  `prompt_tokens`, `cached_tokens` and exactly one outcome field.
  A missing fingerprint uses `serial_trial.digest(None)` and triggers a warning.
  A null cache count makes the trial inconclusive. Keep digests private.
- Plans are limited to 8 MiB, each log to 128 MiB and each line to 256 KiB.
  At most 20,000 pairs times passes are accepted. Use unique response IDs
  across both sessions. Protect original files independently against edits.

## Interpret the aggregate report

| Exit | Meaning |
|---|---|
| 0 | All planned comparisons agreed and the required evidence was present. |
| 1 | An outcome changed within a session or between conditions. Inspect the breakdown. |
| 2 | A plan, input, exposure or coverage check failed. No comparison verdict. |

All disabled requests must report zero. The first enabled request must
start at zero. Other probes may already hit during pass one. All later enabled
passes require positive reuse. The strict rule can withhold a verdict under
eviction. Keep those sessions and investigate them separately.

`groups` gives each group's within-session first-versus-later and later-only
comparisons, plus same-pass comparisons across conditions. A stable disabled
ranking might match either enabled ranking or neither. The nested counts
`of_those_first_on_measured_zero` and `of_those_off_matches_first_on` narrow
the first-only group successively. `matched_on_first_only_off_stable` counts
pairs where that pattern appears on either, both or neither member.
A detected pattern warrants further testing. No field establishes causation.
