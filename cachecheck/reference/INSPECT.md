# Inspect AI reference

New here? Start with the [short guide](../INSPECT.md).

Tried with Inspect AI 0.3.298 on Python 3.12 and a llama.cpp server. Inspect
reads the logs itself, so CacheCheck must be installed next to it. Both log
formats work, `.eval` and `.json`. A folder works if it holds one log.

## How two runs are compared

Samples are matched by their ID and epoch. A sample counts only if both runs
finished it and its input, target and choices are the same. These are listed as
not compared:

| Reason | Meaning |
|---|---|
| in one run only | the other log does not have this sample |
| another input | the question, the target or the files of the sample differ |
| another first request | the solver built another prompt, for example with shuffled choices |
| marked invalid | someone marked the sample as invalid in Inspect |
| did not finish | the sample ended with an error or without an answer |
| stopped | by a time limit, a budget or by hand. A message or token limit is a normal end |
| Inspect's own response cache | at least one answer was copied from an earlier run (`--cache`) |
| no call to the tested model | the log shows no request to it |
| no cached token count | at least one request has no count. A missing count is not a zero |

Both runs must have the status `success` and the same task, dataset and model.
The name of the provider in front of the model may differ. Two copies of one run
are refused.

**Only the cache may differ.** If the version of the task, the solver, the
options of a scorer, the model that grades, the sandbox, a limit or a generation
setting such as `top_p` differs too, there is no result. The screen names what
differs. Package versions and the server address are only listed.

"No grade changed" needs enough proof: at least 80% of all samples compared, and
at least 80% of these with reused tokens.

## When a change counts

A sample that a scorer could not grade is left out for this scorer. For each
scorer that both runs have, a grade that differs falls into one of these
groups. Only the first one counts as changed:

- **Changed.** The model wrote something else and the run with the cache reused
  tokens for this sample.
- **Same answer, other grade.** The scorer is not stable.
- **Same answer, other grade, and the grading model used a cache.** The cache of
  the grader can be the reason. Turn it off, then compare again.
- **Nothing was reused for this sample.** The cache cannot be the reason.
- **Changed by itself.** With `--again`: two runs with the same setting did not
  agree.

"What the model wrote" covers all of its messages and tool calls, not only the
last answer. If only the other groups have samples, there is no result (exit
code 2). With `--again`, a change must count in both pairs.

A grade is any score value: a letter, a number or a list. *Better* and *worse*
are shown only for numbers and for Inspect's letters C, P, I and N.

## Check of the reused tokens

CacheCheck reads the cached token counts that Inspect stores for each request to
the tested model. Requests of a scorer are kept apart. One run must have reused
tokens and the other must have none. The order of the two logs does not matter.
An explicit zero means no reuse was reported. A missing count leaves reuse
unknown. If either log lacks counts throughout, the comparison gives no result.
When only some counts are missing, the normal comparison excludes those samples
and records the total in `not_compared.no_cache_count`.

In JSON, `samples_with_reuse` and `samples_without_cache_count` follow the
order of `files` and cover the samples retained in the report. In particular,
zero confirmed hits with missing counts cannot establish zero reuse.
Use `status` and `exit_code` to check that the comparison was conclusive.

The counts show what was reused, not how the server was set. A cache that is on
but was never used looks the same as a cache that is off.

| Server | What it needs to report the counts |
|---|---|
| vLLM | `--enable-prompt-tokens-details`, or `-M enable_prompt_tokens_details=true` if Inspect starts the server |
| SGLang | `--enable-cache-report` |
| llama.cpp | nothing |

`--skip-hit-check` leaves this check out and allows other settings to differ. Use
it to compare two servers or two settings. The first log is then the first run.
The screen names each setting that can be the reason for a change.

A difference between two single runs can still be chance. Send one request at a
time (`--max-connections 1`), use temperature 0 and repeat with `--again`.

## Replay one sample after a restart

An agent sample is a series of requests. This checks if its answers change when
the server restarts partway. It needs the raw requests, which Inspect saves only
if you ask for them:

```sh
inspect eval task.py --model openai-api/local/MODEL --temperature 0 --max-tokens 1024 \
    --max-connections 1 --log-model-api --log-dir session
llm-cachecheck replay import session/LOG.eval --sample-id ID --target 3 --out plan.json
```

`--target` is the first request after the restart. Leave it out to see how many
requests the sample has. Then [run the plan](../REPLAY.md#2-run-it-four-times) on
your own server.

The sample must have ended without an error, a retry or a limit, with one
request at a time and no calls by a scorer. If something is missing, the output
names the reason and the next step. Inspect sometimes writes tool arguments
again with other spaces. The plan then has `history_status` `unverified`. It
still holds the requests that were sent.

The plan holds your prompts and answers. Keep it private.
