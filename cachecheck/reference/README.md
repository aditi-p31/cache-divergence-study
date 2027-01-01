# CacheCheck reference

Every option, rule and limit of the server check. New here? Start with the [front page](../README.md).

## How the diagnostic works

Serving stacks reuse the cached key-value state of a shared prompt prefix. A
cache hit and a recomputation run different operations, so with greedy
decoding a small numeric change can flip a token. After that the answer goes
its own way. This is known behavior: the llama.cpp server README says that
`cache_prompt` "can cause nondeterministic results". What varies is how often
it happens on your model, weights and build. `cachecheck` measures that.

It sends short two-turn conversations with greedy decoding and compares the
second answer on two paths:

- **cache path:** turn 2 reuses the state the server wrote while it generated
  turn 1
- **recompute path:** turn 2 is processed from scratch

Each path runs twice. With the default hit check, a probe counts as valid
only when all of these hold:

- each reply is a complete text response, with `completed` status when
  supplied. Streaming fragments, incomplete requests, truncated input,
  audio and inconsistent completion subcounts invalidate that probe
- each path repeats its own answer, reasoning and finish reason
- response IDs, when supplied, stay unique per endpoint for the entire run
- the reported model and fingerprint stay consistent when supplied
- required counts are present, the first turn starts cold, and matching
  requests have consistent prompt lengths
- the server's own counts show that the cache hit covered the turn-1 answer,
  to within `--hit-tolerance` tokens and at least past the turn-1 prompt
- the server's own counts show that the recompute path reused nothing

**Check that each repeat reaches the model.** Turn off whole-response
caching in gateways and clients. Keep the model server's prompt cache
configured for the test. Two fresh requests can produce identical text.
A replay can produce identical text and reuse the earlier response ID.

CacheCheck checks the top-level `id` on every chat reply. Each
endpoint must either omit this field throughout or supply a new nonempty,
printable string with no surrounding whitespace on every call. A repeated,
invalid or intermittently missing ID fails the probe. In aggregate mode
look for `invalid_response_id` and exit 2. This can also indicate a server
that assigns the same placeholder ID to distinct requests.

Separate servers may use the same local counters. The check groups requests
by URL scheme, host, effective port and base path, ignoring trailing slashes.
It cannot identify different routes to a shared backend. A service can
omit IDs or assign a new ID to a cached answer. Check fresh execution
using trusted service logs. The tool keeps no response IDs in its reports.

To keep answers, server addresses and model identifiers out of reports
and terminal output, see [Aggregate reports for CI](#aggregate-reports-for-ci).

## Run it

The server diagnostic also works as a single file. Download
[`cachecheck.py`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/cachecheck.py)
and run `python cachecheck.py` in place of `llm-cachecheck`. See `--help` for
the options in your copy. Each conversation takes six requests, so a run of the 20
built-in conversations sends 120.

**llama.cpp.** The cache is switched per request. Start the server with one
slot, because the default is several slots that share a cache. Turn the
host-memory prompt cache off to match the study's controlled runs:

```bash
llama-server -m model.gguf -np 1 --cache-ram 0 --port 8080
llm-cachecheck --base-url http://127.0.0.1:8080
```

**vLLM or SGLang, one server.** Start the server with prefix caching on (the
default) and with cached-token reporting on. The tool sends every request with
a `cache_salt`. The two turns of the cache path share one salt, so turn 2
reuses the state of turn 1. Each recompute request gets a salt that no other
request has used, so it cannot reuse any cached state.

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000 \
    --generation-config vllm --enable-prompt-tokens-details
llm-cachecheck --mode one-server --base-url http://127.0.0.1:8000 \
    --model Qwen/Qwen2.5-3B-Instruct
```

For SGLang, add `--enable-cache-report` and `--sampling-defaults openai`.
On real vLLM 0.33.0 and SGLang 0.5.23 servers (SGLang with CUDA graphs disabled), the recompute answers in this mode had the same text as those of a second server with prefix caching off, on all 20 conversations in every run ([details](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck-0.3-validation/README.md)).

The server must honour `cache_salt`. If it does not, the recompute requests
reuse cached state, the tool marks those probes as inconclusive and says so,
and the two-server setup below still works. The server must also report cached
tokens, so `--skip-hit-check` is not available in this mode.

This mode compares a cache hit with a cache miss on one server. From reading
the vLLM 0.33.0 and SGLang 0.5.23 source, a miss on a standard attention model,
served without a KV connector such as LMCache, takes the same code path as on a
server with prefix caching off. For some setups, for example models with Mamba
or sliding-window layers, or speculative decoding, turning prefix caching on
also changes how the server handles requests that miss. To compare with
caching off there, use two servers.

Run it on a server that gets no other traffic, such as a staging copy. On a
busy server, batching with other requests can change answers by itself. The
tool's repeat checks mark many such probes as inconclusive, but they cannot
rule out a difference caused by other traffic.

**vLLM, SGLang or another OpenAI-compatible server, two servers.** The cache
is a server setting, so serve the same model twice, once with prefix caching
on and once with it off. Both servers must report cached tokens. For vLLM on
one 24 GB GPU (a 3B model, so two copies fit):

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000 --gpu-memory-utilization 0.45 \
    --generation-config vllm --enable-prompt-tokens-details
vllm serve Qwen/Qwen2.5-3B-Instruct --port 8100 --gpu-memory-utilization 0.45 \
    --generation-config vllm --enable-prompt-tokens-details --no-enable-prefix-caching
llm-cachecheck --mode two-servers --base-url http://127.0.0.1:8000 \
    --nocache-url http://127.0.0.1:8100 --model Qwen/Qwen2.5-3B-Instruct
```

For SGLang, add `--enable-cache-report` and `--sampling-defaults openai` to
both servers, and `--disable-radix-cache` to the second one.

Make sure each server really started on its own port. If another process
already holds a port, it can answer for it: RunPod's standard images, for
example, run an nginx proxy on port 8001 that forwards to port 8000, so both
URLs would reach the same server.
The tool then reports the recompute path reusing cached tokens and marks every
probe invalid, so check the server logs if that happens.

Tested on real servers (one RTX 4090; the tool's 20 conversations). The two-server and llama.cpp rows are from 2026-11-11 and 11-12 UTC ([currency note](https://github.com/aditi-p31/cache-divergence-study/blob/main/CURRENCY_CHECK_2026-11.md)); the one-server rows are from 2026-11-14 UTC ([details](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck-0.3-validation/README.md)):

| Server | Model | Conversations with a different turn-2 answer | Both caches off |
|---|---|---|---|
| vLLM 0.33.0, two servers | Qwen2.5-3B-Instruct, BF16 | 14 of 20, in each of 5 runs | 0 of 20 |
| SGLang 0.5.23, two servers (CUDA graphs disabled) | Qwen2.5-3B-Instruct, BF16 | 12 of 20, in each of 2 runs | 0 of 20 |
| llama.cpp v0.9.0 | Qwen2.5-7B-Instruct, Q4_K_M | 11 of 20, in each of 2 runs | |
| vLLM 0.33.0, one server | Qwen2.5-3B-Instruct, BF16 | 14 of 20, in each of 2 runs | |
| SGLang 0.5.23, one server (CUDA graphs disabled) | Qwen2.5-3B-Instruct, BF16 | 12 of 20, in each of 2 runs | |
| SGLang 0.5.23, one server, default settings | Qwen2.5-3B-Instruct, BF16 | 12 of 20, in each of 2 runs | |

If you run it, an [issue](https://github.com/aditi-p31/cache-divergence-study/issues) with what you saw is welcome.

Two server processes can also differ for other reasons. To check that, start
both with prefix caching off and run with `--skip-hit-check`. Every probe
should come out the same. If the servers report zero cached tokens, the run
still ends with exit code 2, because it did not test the cache.

With `--skip-hit-check` the tool compares only the texts. The report then says
`"cache_use": "not confirmed"`. If a server does report cached tokens and they
show that the cache was not used, or was used on both sides, there is no verdict.

Options: `--probes` reads your own conversations (next section), `--n` sets
the number of probes (default: all), `--max-tokens` the answer length
(default 256), `--out` the JSON report path. An earlier report under the default
name is kept with its date, and one that you name yourself is replaced. Any other
file is refused before the first request, also your `--probes` file. If your server caches in blocks or
pages larger than 64 tokens (32 in version 0.18.0 and earlier), set
`--hit-tolerance` to that size, or cache hits can look too short. With large pages, also ask for longer turn-1 answers, so
the hit can reach past the prompt.

When combining CI settings, give `--probes` and `--n` one value each.
Conflicting repetitions stop with exit 2 before the first request.
To run several sets together, combine them in one JSON Lines file.

Models that think before answering need thinking turned off for this check.
Their templates often drop past thinking from the history, which shortens the
cache hit, and the tool marks those probes as inconclusive.

## Plain completions

Base models and some research engines have no chat template and answer only at
`/v1/completions`. Add `--completions` (version 0.10.0 or later). It works with
every mode:

```bash
llm-cachecheck --base-url http://127.0.0.1:8080 --completions
```

The built-in questions are sent as `Question: ... Answer:`. Your own
conversations from `--probes` are sent exactly as you wrote them: `turn1`, then
the model's answer, then `turn2`, with nothing added in between. So put any
spaces or line breaks you need into `turn2`. An empty line is added only
between two `messages` in a row that are not answers, such as a system prompt
and the first question.

### A server that refuses `cache_salt`

Some servers stop with an error when a request has a field they do not know.
Start the model twice, with prefix caching on and off, and add `--no-salt`:

```bash
llm-cachecheck --mode two-servers --completions --no-salt \
    --base-url http://127.0.0.1:8000 --nocache-url http://127.0.0.1:8100 \
    --model MODEL
```

- Restart the caching server before each run. Without a salt, answers from an
  earlier run are still in its cache.
- Turn 1 is asked once and turn 2 twice. The second turn 2 can also reuse the
  first one, so the two cached requests are not the same size.
- Conversations that start with the same text can reuse each other's cache.
  The tool marks them as inconclusive when the server reports cached tokens.
- If the server does not report cached tokens, add `--skip-hit-check`. The
  cache hit is then assumed, and the report says so.

[Steps for vllm-rlt](../VLLM_RLT.md), an engine for looped models.

`--completions` was tried with a real llama.cpp server. The salt-free mode was
tested only against a stand-in server.

## Sampled answers

Most apps do not run at temperature 0. Add `--temperature` (version 0.11.0 or
later) to check the setting you really use:

```bash
llm-cachecheck --base-url http://127.0.0.1:8080 --temperature 0.7
```

Every request carries the same seed (`--seed`, default 42), so the same request
should give the same answer again. The tool tests that: each answer is made
twice, and one that does not repeat does not count. What is left is the effect
of the cache.

A model can pass at temperature 0 and still change here. We ran the 20 built-in
conversations with `--max-tokens 96` on llama.cpp b10434 on a laptop GPU:

| Model, 4-bit | Temperature 0 | 0.7 | 1 |
|---|---|---|---|
| Qwen2.5 1.5B | 0 of 20 changed | **6 of 20** | 4 of 19 |
| Qwen2.5-Coder 0.5B | 0 of 20 changed | 1 of 20 | 5 of 20 |

These are single runs with short answers. In the run with 19, one conversation
was too short to count.

If no answer repeats, the run ends with exit code 2 and says that the server
may not use the seed. Other sampling settings, such as `top_p`, stay as the
server sets them. For vLLM, `--generation-config vllm` keeps the model's own
defaults out.

## Same text, different scores

An answer can stay the same while the numbers behind it move. Add `--logprobs`
(version 0.10.0 or later) to compare the log probability of each token too:

```bash
llm-cachecheck --base-url http://127.0.0.1:8080 --logprobs
```

```text
0 of 8 answers changed with the cache on.
Token scores moved in 8 of 8, in 8 of them without a change in the text (319 tokens compared).
Largest move: 0.0034 with the cache, 0 when the same request was repeated.
```

This is a real run on a laptop CPU with llama.cpp and `--n 8 --max-tokens 40`. The
model was Qwen2.5-Coder 0.5B in 32-bit, converted from its 4-bit file.

Scores are compared up to the first token that differs. The exit code still
depends on the text only. The server must return `logprobs` for every token. If
the list is not complete, the scores of that conversation are not compared, and
the tool says so.

## Run it on your own conversations

The built-in conversations are short and generic. To check the kind of
prompts your application sends, put your own in a JSON Lines file, one
conversation per line, and pass it with `--probes`:

```bash
llm-cachecheck --base-url http://127.0.0.1:8080 --probes my_conversations.jsonl
```

Each line has one of two forms
([example file](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/examples/conversations_example.jsonl)):

```json
{"id": "returns-1", "turn1": "A customer wants to return shoes bought 40 days ago. ...", "turn2": "Rewrite the reply so it offers store credit instead."}
{"id": "sql-1", "messages": [{"role": "system", "content": "You are a careful SQL assistant."}, {"role": "user", "content": "Write a query for the ten largest orders."}], "followup": "Change it so it only counts orders created in 2025."}
```

- `turn1` is the first user message and `turn2` the follow-up.
- In the longer form, `messages` is the conversation up to and including the
  turn-1 user message, so it can carry your system prompt and earlier turns.
  `followup` is the turn-2 user message.
- `id` is optional and is copied into the report.
- Each message has only `role` and text `content`. Supported roles are
  system, developer, user and assistant. Version 0.7.0 and later reject extra message
  fields before sending anything. Use [replay](../REPLAY.md) for supported tool histories.

The tool generates the turn-1 answer itself and builds turn 2 on it, as with
the built-in conversations, and it always decodes greedily. A file that holds
one JSON array of these objects also works.

Let turn 1 ask for an answer of a few sentences. The tool counts a cache hit
only when it reaches past the turn-1 prompt into the answer. A server that
caches in blocks (vLLM uses 16 tokens by default) can stop the hit at the
prompt when the answer is short, and the probe is then inconclusive.

The default JSON report saves every answer. Keep it private. The default
terminal output can include model names and server errors that quote inputs.

## Reading the result

A real run on Apple Silicon (Metal) with Qwen2.5-3B-Instruct at Q4_K_M,
llama.cpp b12138, `-np 1 --cache-ram 0`, default options:

```
probe  1/20: same
...
probe 10/20: DIFFERENT (from character 578)
...
probe 13/20: DIFFERENT (from character 235)
...
probe 15/20: DIFFERENT (from character 376)
...
3 of 20 answers changed with the cache on.
```

All 20 probes were valid. On every probe the server reported that the cache
hit covered all of turn 1 and its answer, and that the recompute path reused
nothing. The full report (made with a pre-release build of 0.2.0) is in
[`examples/qwen2.5-3b-q4km_metal_b12138.json`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/examples/qwen2.5-3b-q4km_metal_b12138.json).
It took about 15 minutes on a laptop.

| Default exit status | Meaning |
|---|---|
| 0 | No valid probe differed, and at least 80% of probes were valid |
| 1 | At least one valid probe differed and the reported serving identity stayed stable |
| 2 | Serving identity changed, or no valid difference was found and coverage or requests failed |

A usage error (a bad or conflicting option) also exits with status 2, before
any request is sent and without writing a report.

The default JSON report keeps every answer, the finish reasons, token counts, cached
token counts and the server build.

The rate is specific to these short probes. It is not comparable to the
episode rates below, where one agent episode chains about ten requests.

## What to do about a difference

For runs that must repeat, turn prefix reuse off and record that setting with
your results:

- llama.cpp: `"cache_prompt": false` per request, or `--no-cache-prompt` for
  the server
- vLLM: `--no-enable-prefix-caching`
- SGLang: `--disable-radix-cache`

A difference warrants checking whether the change matters for your own
task. Confirm that the control server actually reports zero cached tokens.

## Aggregate reports for CI

With a dedicated llama.cpp server running as above, use the installed command.

```sh
llm-cachecheck --base-url http://127.0.0.1:8080 \
    --share-only --out summary.json
```

This sends the usual requests and prints a single JSON object. It creates
only the specified summary file and refuses to replace an existing file.
Omit `--out` for `cachecheck_summary.json` or use `--out -` for stdout alone.
The option works with all three modes and with `--probes`. For example, a
CI job can keep its usual provider flags and append `--share-only --out -`.

The report has a schema version, tool version, mode, probe set type, actual
hit tolerance, outcome, issues and summary counts. It omits conversation
text, answers, identifiers, filenames, digests, endpoints, API keys, model
names, server metadata and raw errors. Diagnostics on input or output errors
are deliberately brief. Prompts still go to your chosen server. Protect
server logs, shell history, command tracing and environment variables
separately. Review even aggregate counts before sharing small workloads.

**Read the counts.** Planned probes equal failed probes plus completed
inconclusive probes plus valid probes. `probes_valid` follows the selected
checks. `probes_verified` counts valid probes with hit checks enabled.
With `--skip-hit-check`, 20 repeatable comparisons can give 20 valid probes,
zero verified probes and an inconclusive outcome. `probes_diverged` counts
valid comparisons where the answer or reasoning changed. A text difference
alone says nothing about correctness.

Both coverage percentages use all planned probes as the denominator.
Missing, malformed or conflicting required counters contribute to
`probes_telemetry_unknown`. In particular, if the server supplies both
`usage.prompt_tokens_details.cached_tokens` and `timings.cache_n`, they
must agree. Reuse on a recompute request contributes to `probes_recompute_reuse`. These counts can overlap.
`multiple_slots` is null when the server did not report a slot count or the
mode does not query it. The `probes_truncated` count includes any completed
probe with at least one length stop. A repeatable truncated comparison
describes output inside the configured budget only.

| Aggregate exit | Outcome | CI handling |
|---|---|---|
| 0 | `no_difference_detected` | No valid comparison differed in this run. Retain the coverage count. |
| 1 | `divergence` | Check the change against the previous build and score the affected task before drawing conclusions. |
| 2 | `inconclusive` or no report | Hold the comparison. Check the issues, correct the setup and rerun. A missing report can also indicate an argument or file error. |

In aggregate mode a failed request, serving identity changes, inconsistent
counts or finish reasons, skipped hit checks, unknown required
telemetry, cache reuse during recomputation, malformed llama.cpp properties,
reported multiple slots or less than 80% valid coverage takes precedence
over a difference. An unavailable `/props` endpoint leaves the slot count
unknown. Check it manually. For example, one difference and 19 failed
probes gives exit 2, with the difference and 5% coverage both visible.
Treat a report as a diagnostic for the exact workload and configuration.
Keep the model revision, build, hardware and settings in a separate private
run log so you can reproduce the comparison.

### Optional private run manifest

To match an aggregate to a run later, add a separate local manifest.
On a POSIX machine with `model.gguf` in this directory and a dedicated
server running that file, record an environment label for the exact backend,
hardware, server flags, template and isolation settings. Change the label
whenever any of these change.

```sh
MODEL_SHA=$(shasum -a 256 model.gguf | awk '{print $1}')
llm-cachecheck --base-url http://127.0.0.1:8080 \
    --share-only --out summary.json \
    --private-manifest private/run.json --model-sha256 "$MODEL_SHA" \
    --environment-id metal-single-slot-ram0
shasum -a 256 summary.json
```

Compare the last digest with `summary_sha256` in the **private** file.
It covers the exact UTF-8 aggregate JSON, including the final LF. The
manifest is created exclusively with owner-only permissions (0600).
Use fresh, distinct paths for every run. Do not upload the private file
as a CI artifact. Public JSON is unchanged.

- `--model-sha256` accepts 64 hexadecimal digits. For sharded weights use
  the digest of a frozen manifest covering every shard. This value is
  operator-supplied. The client cannot verify what the server loaded.
- The manifest keeps a recognized llama.cpp build from `/props` separate
  from the supplied build. Without a recognized report, specify
  `--engine-build`. Use a short release such as `vLLM-0.33.0`, a llama.cpp
  build or a hexadecimal commit ID. In two-server mode verify that both
  servers use the same build and weights before running.
- The file includes UTC start time, the tool source digest, decoding
  settings and a fingerprint of the ordered, selected conversations. The
  fingerprint excludes probe IDs. It may still identify a known workload.
  Neither file includes prompts, responses, credentials or server addresses.
  The digest links files with identical content. It cannot authenticate an
  operator or distinguish two runs with byte-identical public summaries.

- Each private manifest includes a random run ID, the optional environment
  label and ordered probe outcomes. The checksum detects accidental changes.
  Keep these files private even when sharing the aggregate.

### Upgrading to 0.11.0

The original diagnostic and evaluation workflows keep their exit codes.
Use the example scripts for the installed release. Version 1 serial plans
and observations remain readable. Prepare a new version 2 plan to bind
each session to its trial and optionally freeze an answer key. For replay,
collect all receipts with the same installed version.

#### Upgrading from versions earlier than 0.5.1

Collect **both** builds again using the same 0.11.0 installation. The new
checks run while collecting replies. An older pair of reports can still
agree without showing whether every reply passed these checks. Keep the
old files for historical analysis and use fresh paths for the new runs.

#### Private manifests from 0.4.0

CacheCheck 0.4.0 writes private manifest version 1. Version 0.5.0 writes
version 2 so the comparator can check changes in model and server identity.
Public summary files keep schema version 1.

Use `llm-cachecheck compare` from the collection environment.
Keep the same environment label for unchanged settings. A version 1
manifest returns exit 2 with `legacy_manifest_requires_recapture`.
The missing identities cannot be recovered from the aggregate. Retain
old reports for historical analysis.

Version 2 stores separate SHA-256 digests of the requested model, model
reported in chat responses, llama.cpp model filename from `/props` and
system fingerprint. Absent fields are null. A consistently absent field
provides no evidence of identity. The private digests can reveal a guessed
name, so keep them out of logs. The environment label and engine build
remain visible in the private file. Use nonsecret values for these fields.

Version 0.5.0 also rejects contradictory error and completion data,
ambiguous JSON fields, non-assistant roles and inconsistent token totals.
A model or fingerprint that appears or disappears partway through a run
makes that run inconclusive. Servers that always omit these fields can
still be compared. Independently check the weights and deployment identity.

## Compare two builds

With full reports, [two files and one command](../UPGRADE.md) are enough. This section is for
`--share-only` runs, where prompts and answers must stay out of every file.

**After upgrading CacheCheck**, capture fresh reports and private manifests
for both builds with the same pinned installation. The comparison checks
the version and source digest of each capture against the other. Two old
runs can still compare successfully because the summaries omit the original
responses. A version or source mismatch returns exit 2 (`tool_mismatch`),
even with `--allow-engine-change`.

Run the command above twice with fresh report and manifest filenames.
For example, save the second pair as `candidate.json` and
`private/candidate.json`. Do not let a shell with `set -e` discard a
diagnostic result of 1. It means a difference was observed. Stop on 2.

```sh
llm-cachecheck compare summary.json private/run.json candidate.json private/candidate.json
```

**For release jobs, verify which two runs you received.** Reversing these
arguments can turn a new difference into a resolved one. Different probes
can also diverge in two runs with byte-identical public summaries. The
private manifest identifies the run and contains its ordered outcomes.

CacheCheck 0.5.1 adds two options for this check. In the
trusted collection job, compute the SHA-256 of each **whole private file**
as soon as the capture finishes. For example, run
`shasum -a 256 private/run.json` on macOS or `sha256sum private/run.json`
on Linux. Keep the first field privately with the intended release, role
and attempt. The internal `manifest_sha256` field covers different bytes.
Supply the two lowercase digests through protected settings, independently
of the downloaded files. Run on a private worker with shell tracing off.

```sh
set -eu
exec llm-cachecheck compare summary.json private/run.json candidate.json private/candidate.json \
    --baseline-manifest-sha256 "$BASELINE_MANIFEST_SHA256" \
    --candidate-manifest-sha256 "$CANDIDATE_MANIFEST_SHA256"
```

Each manifest already checks the corresponding summary. A missing partner,
repeated option, malformed digest or changed file returns 2. Preserve the
original bytes, including line endings. Omit both options to keep the
original comparison, which leaves selection of both runs to the operator.
Hold the release on any nonzero exit. The digests cannot detect stale
settings delivered together with stale files or verify the serving host.

Use `--allow-engine-change` only for an intentional engine upgrade.
If the server reports its build automatically, omit `--engine-build` or
supply that exact string. On servers without a reported build provide the
version explicitly. Keep the environment label stable only when all other
conditions match. From source use `python3 compare.py` in this directory.

The comparison requires distinct runs, all probes verified, consistent
summary and manifest digests, and matching tool, model, environment,
ordered workload and settings. llama.cpp must report one slot. The
operator supplies the weights digest and environment label. The tool
cannot verify the loaded weights, hardware or server flags.

With version 2, all three model identifiers must match across runs,
including whether each was present. A different requested alias also
requires a fresh baseline. A reported fingerprint can change only when
the engine build changes and `--allow-engine-change` is set. Missing
fingerprint coverage on one side still blocks comparison. The resulting
`reported_model_observed`, `fingerprint_observed` and `fingerprint_changed`
flags describe these checks without exposing any names or digests.

If your policy requires reported identity, require both
`reported_model_observed` and `fingerprint_observed` to be true after
checking the exit code. Neither field confirms the server loaded the
expected weights. Verify them separately on the serving host.

The comparison pairs submitted conversations by position. The model
generates the first reply independently in each build. A different reply
can change the second prompt. An exit of 0 concerns cache-related text
differences within the configured token budget. A stable count cannot
establish identical answers across builds, unchanged accuracy or untruncated
outputs. Check the truncation counts and use repeated scored tasks for
quality decisions.

| Exit | Interpretation |
|---|---|
| 0 | No newly divergent probe. Check `divergent_both` for existing differences. |
| 1 | At least one probe changed from matching to divergent. Review it even if another difference disappeared. |
| 2 | Evidence is incomplete or incompatible. Check the fixed reason code before rerunning. |

### Try the comparison offline

Install the package as shown above. From the repository root on a POSIX
machine, run the [CI example](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/examples/ci_gate.py). It replaces HTTP
with synthetic responses, runs the installed diagnostic and comparison
entry points, and removes both private manifests before printing the
aggregate result.

```sh
python3 cachecheck/examples/ci_gate.py
```

The first probe stops diverging and the second starts. Each build has
one difference. Look for `newly_divergent: 1`, `no_longer_divergent: 1`
and `gate_exit: 1`. The example exits 0 when it reproduces this result.
Add `--enforce` to exercise the expected failing CI step. Exit 2 means
the example failed to produce the expected comparison.

For a real offline job, give the runner read access to the two previously
collected report and manifest pairs. Use the matching comparator
(`llm-cachecheck compare` from the collection environment) and propagate its exit code. Append
`--allow-engine-change` for an intentional engine upgrade. Keep only
the aggregate JSON in shared logs. A new divergence warrants review.
To measure its effect on correctness, [check repeated task scores](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/EVALUATION.md).
For a gate on those results, see [comparing scored builds](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/EVALUATION.md#compare-scored-builds-in-ci).

## Compare paired task scores

For new trials, [record four responses with cache counts](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/EVALUATION.md).
For data with only one score per path use [the offline score importer](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/examples/scored-pairs.md) to summarize
an existing evaluation. In one archived 500-item run, 227 answers changed
text and 12 changed correctness. The importer reads a separate CSV of
paired scores. The cache probes themselves measure answer differences.

## Try it without a server

In a fresh virtual environment, install [llm-cachecheck](https://pypi.org/project/llm-cachecheck/).
The package named `cachecheck` is unrelated. The commands below use 0.18.0.
To install from a source checkout, use
`python3 -m pip install ./cachecheck` from the repository root in place of
the first command.

```sh
python3 -m pip install llm-cachecheck==0.18.0
llm-cachecheck --version
llm-cachecheck demo
llm-cachecheck demo --score-gate
```

The first demo replays 120 archived responses. Expect 20 verified probes,
3 differences and 14 probes with a length stop on at least one request.
The first demo exits 0 when it reproduces the historical result. Its JSON
records the diagnostic exit code of 1. No new answers are generated.

The second demo runs the installed score comparison on synthetic data.
Both builds answer one of two warm questions correctly. One answer regresses
and one recovers. Look for `warm_losses` and `warm_gains` of 1 and
`review_required` in the nested report. The demo exits 0 when it reproduces
the expected failure. A real score comparison returns the policy exit code.
Both demos run offline without model weights.

### Check saved responses from your own scorer

CacheCheck includes `llm-cachecheck chat`. Use the installation
above and check the version with `llm-cachecheck chat --version`.

```sh
llm-cachecheck chat demo --keep example
llm-cachecheck chat telemetry example/baseline.jsonl --expected 12
```

The first command creates synthetic files in a new directory. The second
counts six positive cache readings and six measured zeros. Check the
[recorded chat guide](../examples/recorded_chat/README.md) for the JSONL
format, a release check that catches a loss hidden by equal totals, and
how to protect both exports against mix-ups.

| What you want to check | Command after installation | What it tells you |
|---|---|---|
| A known example | `llm-cachecheck demo` | Whether the archived comparison reproduces |
| Your staging endpoint | [`llm-cachecheck --share-only`](#aggregate-reports-for-ci) | How often verified cache and cold answers differ |
| Two builds or restarts | [`llm-cachecheck compare`](#compare-two-builds) | Which direction the probe counts moved, including new differences |
| A local numeric task | [`llm-cachecheck collect`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/EVALUATION.md#run-a-local-numeric-evaluation) | Four graded responses with cache counts for each question |
| Your own evaluation | [`llm-cachecheck eval`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/EVALUATION.md) | Score changes that repeat in both comparisons |
| Two scored builds | [`llm-cachecheck score-gate`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/reference/EVALUATION.md#compare-scored-builds-in-ci) | Lost correct answers, new warm/cold splits and optional `--min-correct` checks on each candidate path |
| Previously paired scores | [`llm-cachecheck scores`](https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/examples/scored-pairs.md) | Descriptive totals without an exposure check |

For a checkout-only replay, run `python3 cachecheck/examples/replay.py`
from the repository root. To try a release check without contacting a
server, [run the synthetic comparison](#try-the-comparison-offline).

## More offline examples

**Have a checkout and Python 3.8+?** Run one example from the repository root. It needs no installation, model or network.

```sh
python3 -IB cachecheck/examples/answer_key/demo.py
```

Both builds pass 9 of 10 warm lookups. One lookup breaks and another recovers. The self-test succeeds when it detects the loss. The [exact-answer guide](../examples/answer_key/README.md) covers score review. For a release using service records, [check both traces in the scoring job](../examples/answer_key/COLLECT.md#require-both-trace-checks-in-one-job). Require the trusted collector to exit 0 and emit one current JSON result with `exit_code` 0 and `both_traces_checked` equal to boolean `true`. Hold on anything else.

**Preparing a release check?** Rehearse the full comparison with synthetic collector records.

```sh
python3 -IB cachecheck/examples/answer_key/rehearse.py
```

The corrected answers pass. The regression produces a failed JUnit check. A conflicting cache observation stops the job before it writes a report. The rehearsal itself exits 0 when all three outcomes match. Use the [collector instructions](../examples/answer_key/COLLECT.md) for a real deployment.

Install [CacheCheck 0.18.0](https://pypi.org/project/llm-cachecheck/0.18.0/) in a fresh Python 3.8+ environment. To install this checkout instead, run `python3 -m pip install ./cachecheck` from the repository root.

```sh
python3 -m pip install llm-cachecheck==0.18.0
llm-cachecheck demo
llm-cachecheck demo --score-gate
```

The first demo replays 120 archived responses and reproduces 3 differences in
20 verified probes. A difference in wording can leave a score unchanged.
The second demo uses two synthetic tasks. One warm answer regresses and one
recovers. The score stays flat and the policy flags the newly failing task.
Both demos exit 0 when the expected behavior is reproduced.

On Linux or macOS, try two more offline checks from the repository root.

```sh
python3 cachecheck/examples/ci_gate.py
llm-cachecheck scores cachecheck/examples/gsm8k-500.csv --expected 500
```

- [Check saved chat responses](../examples/recorded_chat/README.md) with `llm-cachecheck chat demo`. The offline example checks regressions and incomplete cache measurements.
- [Test a CI policy](#try-the-comparison-offline) on two synthetic builds. Both have one difference, but a new probe starts diverging.
- [Replay recorded scores](../examples/scored-pairs.md). A separate archived run found 227 text changes and 12 correctness changes in 500 items.
- [Check a staging server](#aggregate-reports-for-ci) without saving the answers, then [compare builds](#compare-two-builds).
- [Inspect and vLLM GPU pilot](../../cachecheck-inspect-gsm8k/) reproduced three grade changes on 100 GSM8K questions. Check the redacted results offline or rerun the frozen protocol.
- [Compare two scored builds](EVALUATION.md#compare-scored-builds-in-ci) with a minimum correct count per path and an optional JUnit report.
- [Measure a task score](../EVALUATION.md) with repeated hits and cold controls.

For a checkout-only replay with the Python standard library, run
`python3 cachecheck/examples/replay.py`.

## New in 0.7.0

Start with the decision your application makes. A reranker can return the
same winner while changing the two documents sent to a model. A support bot
can always route to the same queue and still be wrong.

Install the release in a fresh virtual environment.

```sh
python3 -m pip install llm-cachecheck==0.18.0
llm-cachecheck doctor demo
llm-cachecheck study demo
```

Both demos run offline. In the recorded price example, three of eight rankings
changed, the winner stayed the same, and the top-two set changed three times.
Every full ranking was wrong. The demo exits 0 after reproducing that result.
Its nested study report exits 1 for review.

| What you need to decide | Next step |
|---|---|
| Can we trust the server's reported cache hits and zeros? | [Check three replies or match independent engine readings](../DOCTOR.md). |
| Does switching caching change routing, search results or price order? | [Generate a starter job and run two isolated sessions](../examples/serial_trial/README.md#start-with-the-installed-commands). |
| Did accuracy, the winner or a shortlist change? Did another deployment see the same failures? | [Compare individual decisions, answer keys and reuse](../STUDY.md). |
| Would restarting at a saved step change an agent's next answer? | [Import a private trace and replay fixed requests](../REPLAY.md#import-a-recorded-session-offline). No tools are executed. |
| Can we ship a model or server upgrade? | [Compare baseline and candidate scores](../EVALUATION.md) alongside the task-specific checks above. |

Use `llm-cachecheck doctor`, `serial`, `study` or `replay` as shortcuts for
the corresponding installed `llm-cachecheck-*` commands. The single-file
diagnostic still runs without installing a package. See the
[migration notes](../CHANGELOG.md) before upgrading an existing job.

## New in 0.6.0

Four new commands check repeatability, prefix reuse and restarts. The demos
run offline after installation. No GPU or API key is needed.

| Question | Start here |
|---|---|
| Did a ranking or decision change on the first pass, later, or throughout? | [Check saved observations](../STABILITY.md) with `llm-cachecheck stability` |
| Can I run the same ordered workload with prefix caching enabled and disabled? | [Serial trial and telemetry preflight](../examples/serial_trial/README.md) with `llm-cachecheck serial` |
| Do previously unstable probes differ from matched controls after deliberate priming? | [Counterbalanced experiment](../CONTROLS.md) with `llm-cachecheck controls` |
| Would a fresh server answer a saved request differently after a restart? | [Replay fixed chat histories](../REPLAY.md) with `llm-cachecheck replay` |

Run these commands in a new virtual environment.

```sh
python3 -m pip install llm-cachecheck==0.18.0
llm-cachecheck stability demo
llm-cachecheck controls demo
llm-cachecheck replay demo
llm-cachecheck serial demo
```

The first three demos use invented data. The serial demo rechecks
[64 local model observations](../examples/serial_trial/README.md#recorded-example)
on invented prompts. All run offline and exit 0 after reproducing their
expected differences. A real comparison returns 0 for
agreement, 1 for a difference and 2 for invalid or inconclusive evidence.
Check the result of the comparison itself. Preparing a plan or collecting
one run cannot establish agreement.

Keep raw requests, receipts and logs private. Review aggregate output before
sharing. A repeatable disagreement can motivate an investigation. It does
not establish its cause, answer quality or the outcome of a live agent task.

## Share your result

The default output includes a short result block with model and build
details. Review these fields or use the aggregate report instead. To share
your result, open a
[result issue](https://github.com/aditi-p31/cache-divergence-study/issues/new?template=cachecheck-result.yml)
and paste the reviewed aggregate or block. Include what decision the
check informed, even if you kept the same setting. Never paste a full
answer report, private manifest or paired evidence CSV.

## Background and citation

`cachecheck` adapts the paired cache-on and cache-off design of the study in
[cache-divergence-study repository](https://github.com/aditi-p31/cache-divergence-study).
The study used Qwen2.5-7B-Instruct on llama.cpp with greedy
decoding, 80 BFCL multi-turn agent episodes and the host-memory prompt cache
off. The share of episodes whose trajectory changed between a cache hit and a
recomputation was 37.4% with F16 weights and 82.5% with Q4_K_M weights, as a
mean over ten server histories.

If `cachecheck` helps your work, please cite the paper:

```bibtex
@article{patodiya2026samerequest,
  title   = {Same Request, Different Answer: Quantization Amplifies
             Cache-Induced Divergence in LLM Serving},
  author  = {Patodiya, Aditi},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3749922},
  volume  = {14},
  pages   = {171967--171984},
  url     = {https://doi.org/10.1109/ACCESS.2026.3749922}
}
```

MIT License. See `LICENSE`.
