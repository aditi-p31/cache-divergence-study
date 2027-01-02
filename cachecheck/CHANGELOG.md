# CacheCheck changes

## 0.18.1

- `check` accepts good cache hits on vLLM 0.34.0 and later, which caches in blocks of 64
  tokens (16 before). Earlier versions could call such a hit too short and end without a result.
- When the server reports no cached tokens at all, `check` says so instead of calling the
  first answer too short.

## 0.18.0

- `repeat` can check that the answer is right, not only that it repeats. Put
  `"expect_answer": "391"` beside the prompt. `--answer` picks the part to compare.
- `"expect_cache": "full"` asks that the whole prompt came from the cache. A partial hit then
  gives exit code 2, for servers that can skip the whole prompt.

## 0.17.1

- [Try an Inspect comparison](INSPECT.md#try-it-without-a-model) with simulated
  support tickets. Both runs score 4/5 but miss different requests.
- Missing cache counters now show as unknown. When the logs cannot establish a
  cache comparison, the report uses neutral run labels.
- JSON reports include `samples_without_cache_count` for each file. Grades and
  exit codes are unchanged.

## 0.17.0

- `repeat` fails when a tool that you expect is not called, also if every reply skips it. Put
  `"expect_tool": "NAME"` beside the request.
- It also fails when that call has a wrong or missing argument, if you add
  `"expect_arguments": {"city": "Paris"}`, and when the arguments are cut off.

## 0.16.0

- `repeat` says what changed in a request with tools: a skipped tool, another tool, the
  arguments or only the wording.
- `repeat --tools-only` ignores the wording, for a check that runs on every release of a server.
- `repeat --as-is` sends your request with nothing added, not even a seed.

## 0.15.0

- `repeat` compares tool calls. A request with `tools` used to end in "request failed".
  The screen now names the tool that each pass called.
  [Does the cache change a tool call?](REPEAT.md#does-the-cache-change-a-tool-call)

## 0.14.0

To check a scheduler trace without a server, run
`llm-cachecheck concurrency demo`. To verify a serial trial before you
start the server, [check its plan against the job](examples/serial_trial/README.md#check-the-private-job-before-reserving-a-server).

- `repeat` can verify an expected hit, miss or reported count per request,
  check completions, isolate prompts across restarts and show control replies.
  Blank start or control options fail before the first request.
- `stability` compares saved text and can bound changes in incomplete runs.
  Two-turn comparisons report follow-up changes separately for matching histories.
- A two-turn test with zero valid comparisons now reports cache use as
  unconfirmed. Existing reports retain their original summaries.
- [Concurrency](CONCURRENCY.md) checks recorded serial and shared batches
  offline. Require observed internal microbatches, joint decoding or both.
  An optional [CPU example](examples/concurrency/README.md) exercises the
  difference between overlapping requests and shared model calls.
- [Study](STUDY.md) can require exact cache counts for each probe and pass
  with `compare --require-matched-cache-counts`. Existing comparisons keep
  their previous requirements unless you select this option.
- Check and import one complete [Inspect AI sample](reference/INSPECT_IMPORT.md) offline.
  The optional reader requires Inspect in the same Python environment.
- [Compact replay](REPLAY.md) preserves the original message sequence and
  decoding settings without storing every growing prefix repeatedly.
  Trim calls after a confirmed difference, then verify a fresh set of runs.
- [Serial trials](examples/serial_trial/README.md) can check a version 2
  plan against its private job before collection. Repeated conversations
  with different decoding defaults no longer count as separate controls.
- Live replay, serial and [doctor](DOCTOR.md) checks now reject explicit
  retry indicators and inconsistent attempt or HTTP status metadata.
  Earlier live checks could accept such replies. Keep original logs and
  repeat affected trials with isolated, fresh servers.
- HTTP errors release their connections after a bounded diagnostic read.
  A stalled response keeps the familiar local server timeout message.

Use the same CacheCheck version for recording and comparing replay
receipts. Standard version 1 replay plans remain readable. Compact plans
need a reader that supports schema 2.

## 0.13.0

- **One word to start:** `llm-cachecheck check` finds the llama.cpp, vLLM, SGLang or Ollama
  server on your computer, picks the right test and runs it. For another server give its
  address or port. `--dry-run` shows the full command first.
- **[Inspect AI](INSPECT.md):** `llm-cachecheck compare cache-on.eval cache-off.eval` shows which
  samples changed grade. It gives no result if the cache was not really off in one of the runs.
- `llm-cachecheck replay import` reads an Inspect AI log, so one sample can be
  [replayed after a restart](reference/INSPECT.md#replay-one-sample-after-a-restart).
- In a terminal, `replay` now answers in plain sentences. Pipes and `--json` still get the same JSON.
- Long checks say how much time is left, and a mistake in a `check` command gets one line.
- The guides write every command as `llm-cachecheck NAME`. The names with a hyphen still work.
- `llm-cachecheck` alone shows four commands to start with. `llm-cachecheck help` shows the rest.
- Every earlier command and option works as before. Without arguments, a command now
  explains itself.

## 0.12.0

- Run `llm-cachecheck help` to see the installed commands grouped by task.
- Use `llm-cachecheck` followed by any of the 18 command names, such as
  `llm-cachecheck scores --help`. The original hyphenated commands still work.
- Installation checks exercise the menu and both command forms in a clean environment.

## 0.11.0

- `--temperature` checks sampled answers, for apps that do not run at temperature 0.
  [How it works](reference/README.md#sampled-answers).
- [`llm-cachecheck-repeat`](REPEAT.md) asks the same prompts several times with the cache on
  and off, and shows which answers move. It also reads the counters of older vLLM versions.
- [`llm-cachecheck-replay run-all`](REPLAY.md#2-run-it) starts and stops your server for
  each replay, so the check after a restart is one command.
- [Check an upgrade](UPGRADE.md): `--baseline before.json` makes a run fail only on new
  differences, and `llm-cachecheck-compare before.json after.json` compares two saved reports.
- A [one-page guide for vLLM](VLLM.md).
- `--out` can no longer replace your `--probes` file or any file that is not an earlier
  report. An earlier report under the default name is kept with its date.
- With `--skip-hit-check`, two addresses of the same server are refused. If the server
  reports that the cache was not used, there is no verdict.
- `--logprobs` says how many tokens it compared, shows very small moves, and leaves out
  incomplete lists.

## 0.10.0

- `--completions` checks base models and servers that have no chat address.
- `--logprobs` shows if the token scores moved although the text stayed the same.
  [Example](reference/README.md#same-text-different-scores).
- `--no-salt` checks two servers that refuse the `cache_salt` field.
  [Both are explained here](reference/README.md#plain-completions).

## 0.9.0

- Check a hosted model with [`llm-cachecheck-hosted`](HOSTED.md). It was run for real
  with OpenAI only. `--short-answers` helps with models that word each answer differently.
- [Ready-made CI steps](CI.md) for hosted and local models. They have not run on GitHub or GitLab yet.
- `llm-cachecheck-local` tests a difference a second time, and it can also check
  [other local servers](reference/LOCAL.md#other-local-servers).

## 0.8.0

- Check a model in Ollama with [`llm-cachecheck-local`](LOCAL.md).
- Test real conversations: [record your app](RECORD.md) or [convert a LiteLLM log](CONVERT.md).
- `llm-cachecheck-demo` shows a changed answer in plain words. Scripts still get JSON,
  because it is used when the output is not a terminal. `--json` always gives it.
- `llm-cachecheck` shows one changed answer after a run, and says in plain words how
  many changed. It never shows answers to your own `--probes` conversations.
- It stops at once if no server answers, and names the server flag to set if cached
  tokens are not reported.
- Shorter guides. All details are in [`reference/`](reference/README.md).
- The summary line on screen has new words. Scripts should read the exit code or the
  JSON report, which work as before.
- Replay receipts from 0.7.0 cannot be mixed with new ones. Finish a running replay with
  the version you started it with.

## 0.7.0

- [Doctor](DOCTOR.md) checks a saved cold, repeat and disabled sequence. Match
  missing readings to independent per-request measurements in a private copy.
- [Serial trials](examples/serial_trial/README.md) now include starter jobs,
  preparation and loopback collection in the package. New plans bind roles,
  order, request hashes, settings and optional reference answers to each run.
- [Study](STUDY.md) separates complete rankings, winners, shortlists, labels,
  paired accuracy changes and per-pass reuse. Compare two deployments by
  probe with optional checks on matching inputs.
- [Replay](REPLAY.md) can import ordered JSONL with a recorded baseline.
  Append-only continuation is checked by default. Transformed histories
  require explicit selection and separate verification.

### Upgrading existing jobs

The original commands keep their exit codes. Version 1 plans and logs remain
readable. Use the matching example scripts for old jobs. Start new trials
with `llm-cachecheck serial prepare` and keep both arms on the same version.
Version 2 adds plan and session identities. Recollect both arms to obtain
them. Changing the version field on a historical log cannot supply that evidence.

Custom `--probes` messages now require exactly `role` and `content`. Extra
fields such as `name` previously went missing during conversion. For histories
that depend on tool calls, use replay. Incomplete replies, explicit truncation
flags other than `false`, conflicting chat and completion text and inconsistent
llama.cpp timing counters can now stop a comparison. Existing length-limit
rules still apply to each workflow. Keep the originals for diagnosis.

## 0.6.0

- Compare 2–128 passes of complete rankings or categorical verdicts. The offline [stability report](STABILITY.md) separates affected probes from pair counts, including first-pass and later disagreements.
- For a global cache switch, run the same fixed order in two fresh sessions. The [serial trial](examples/serial_trial/README.md) checks per-request counters and tracks shared-prefix reuse on the first pass.
- For isolated request-level tests, use a [matched schedule](CONTROLS.md) that reverses condition order between blocks and checks every priming request.
- [Replay saved chat requests](REPLAY.md) from the start or from a restart point. Validate local cache evidence, repeatability and optional baseline choices before reporting a difference. Tool outputs stay fixed.
- Existing commands and their exit codes are unchanged. The sample answer-key workflow also accepts 0.6.0. Keep plans and receipts from the same version together.

## 0.5.1

- Check for repeated response IDs during server probes and numeric collection. Identical text with new IDs is allowed. Servers that omit IDs throughout remain supported. Verify fresh execution independently and recapture both builds after upgrading.
- Check for audio and reasoning output on every request in the plain numeric collector, including both one-token primes. Recollect both runs to apply these checks.
- Reject contradictory workload settings before a live probe starts. The single-run evaluator also rejects conflicting question counts, plan digests and minimum exposure percentages. Equal values remain valid.
- Supply both `--baseline-manifest-sha256` and `--candidate-manifest-sha256` to `llm-cachecheck-compare` to catch reversed runs or a different run with the same public summary. Use digests of the complete private files recorded separately at collection time. Calls without either option retain their existing behavior.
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
