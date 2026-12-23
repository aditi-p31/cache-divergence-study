# Ollama check: details

New here? Start with the [short guide](../LOCAL.md).

`llm-cachecheck-local` sends the CacheCheck conversations to an Ollama server
on your own computer. It compares the answer to the second turn on two paths:

- **Warm.** The model stays loaded after the first turn.
- **Cold.** The model is unloaded first. The command waits until Ollama no
  longer lists it, then sends the same request.

## What was run

Two real runs on 2026-12-21, made on the maintainer's side. Both used one Mac with
Apple Silicon (macOS), one small model (`qwen2.5-coder:0.5b-instruct-q4_K_M`, 398 MB), the
20 built-in probes and the default settings.

| Ollama | Reports reused tokens | Result |
|---|---|---|
| 0.32.6 | No | `NO VERDICT`, exit 2 |
| 0.40.25 | Yes | 19 of 20 probes valid, 1 of these differed. Verdict `divergence`, exit 1 |

No other version, model or computer was tried. The other results in this file were
tested only against a fake Ollama server in `test_local_runtime.py`.

In both runs:

- No request failed, so the unload request and the wait on `/api/ps` worked in all
  20 probes.
- All 20 probes were repeatable: the two warm runs agreed, and so did the two cold runs.
- The loaded size, GPU share and context length stayed the same. The command checks
  them after every reply.

On 0.40.25 the default `--hit-tolerance 1` fitted 19 of the 20 probes. Not tried on a
real server: models that send thinking text, and remote tags.

## Install it

This command is not in `llm-cachecheck` 0.7.0 on PyPI. Install it from a copy
of this repository that has `cachecheck/local_runtime.py`. In the repository
root, run:

```sh
python3 -m pip install ./cachecheck
```

If `--version` prints 0.7.0, you have a build from the repository. The PyPI
release with that number does not have this command.

## Run it

```sh
ollama list
llm-cachecheck-local --model TAG
```

Use a tag exactly as `ollama list` shows it. The command never downloads a
model. The default server is `http://127.0.0.1:11434`. Change it with
`--base-url`. Use `--n 3` for a short first try and `--probes FILE` for your
own conversations.

For a model that sends thinking text, add `--no-think`. In Ollama's source,
thinking is on by default for a model that can think. The second turn sends
back only the visible answer, so the reuse check would probably fall short.

`--out` names the report file (default `cachecheck_local_report.json`). An earlier report
of this command is replaced, once the new one is complete. Any other file that is not empty is
kept, also the one you give to `--probes`: the command stops with exit 2 before it sends anything.
If a file appears there during the run, it is kept too. The new report then stays beside it, and
the command prints its name.

`--timeout` is the number of seconds to wait for one reply (default 300). It
includes the model load. Raise it for a large model that loads slowly.

The command stops before it sends a conversation if Ollama lists the tag as a
remote model. It also stops at the first reply that says it came from one.

The command unloads the model before four of the six requests in each probe,
and once more at the end. The 20 built-in probes need about 80 model loads. Do
not run it on a server that other people or programs are using.

## You need Ollama 0.33.3 or newer for a verdict

A comparison means something only if the warm request really reused the cache.
Ollama reports this in the reply field `prompt_eval_cached_count`. The field is
in the source of release 0.33.3 and not in 0.33.2. Of the versions that have it,
only 0.40.25 was run.

Older versions do not send the field. Ollama 0.32.6 adds the reused and the new
tokens together in `prompt_eval_count`, so that number cannot show reuse. On
such a version the command lists what it saw as observations and exits 2. It never
reports a pass there. The run on 0.32.6 printed:

```
NO VERDICT. No reply said how many prompt tokens were reused (field prompt_eval_cached_count).
The cache may or may not have been used. The lines below are observations, not a pass and not a finding about the cache.
  repeatable probes: 20 of 20
  of these, warm and cold answers differed: 1
```

After this run one line was added to the message:
`By its source, Ollama reports this from version 0.33.3.`

## A real run, line by line

This is the screen output of the run on Ollama 0.40.25. It took 231 seconds. The
probes are the built-in ones, with made-up content. The server ran on a spare port.
The command was run from a copy of the folder `cachecheck/`, without an install:

```sh
python3 -B local_runtime.py --base-url http://127.0.0.1:11500 --model qwen2.5-coder:0.5b-instruct-q4_K_M --out report_full.json
```

```
ollama 0.40.25, model qwen2.5-coder:0.5b-instruct-q4_K_M
model digest: 4ff64a7f502a08b7616edb8ca0a79eb1853fc363d842b7df4b46915d11a3fb09
probe  1/20: same
probe  2/20: same
probe  3/20: same
probe  4/20: same
probe  5/20: inconclusive (cache hit covered 148 tokens, turn 1 and its answer need about 192)
probe  6/20: same
probe  7/20: same
probe  8/20: same
probe  9/20: DIFFERENT (from character 42)
probe 10/20: same
probe 11/20: same
probe 12/20: same
probe 13/20: same
probe 14/20: same
probe 15/20: same
probe 16/20: same
probe 17/20: same
probe 18/20: same
probe 19/20: same
probe 20/20: same

1 of 19 valid probes gave a different turn-2 answer on the warm path.
  median prompt time: warm 23.6 ms, cold 168.7 ms (timing does not prove reuse)
1 of 20 probes were not valid:
  cache hit too short: 1
verdict: divergence (exit 1)
```

The next line named the report file. It is left out here, because it had a private
path of that computer. Then came the block for sharing. Its date is in UTC:

```
---- llm-cachecheck result ----
tool: llm-cachecheck 0.7.0
date (UTC): 2026-12-22 03:13
mode: local (ollama)
engine build: ollama 0.40.25
model: qwen2.5-coder:0.5b-instruct-q4_K_M
GPU or CPU: (fill in)
probe set: built-in
probes: 20 planned, 19 valid, 1 differed
max tokens: 256, seed: 42, hit check: on
-------------------------------
Method: Patodiya, A. Same Request, Different Answer: Quantization Amplifies Cache-Induced Divergence in LLM Serving. IEEE Access, 2026. doi:10.1109/ACCESS.2026.3749922
```

### How to read it

- `same`: the warm and the cold answer to the second turn were equal.
- `inconclusive`, probe 5: the server reused 148 tokens, and the first turn with its
  answer has about 192. So the probe is not counted, whatever the answers were.
- `DIFFERENT`, probe 9: the first 42 characters were equal, then the answers went
  apart. The report says `cached 307 of 307` for both warm requests and 0 for both cold
  ones. Warm, the model wrote "the formula remains the same" and "still 50". Cold, it
  wrote "the formula for the number of steps remains the same" and went on with a
  formula. Each answer came twice.
- `1 of 19 valid probes`: probe 5 is not in this count. A verdict without a difference
  would need at least 16 valid probes of 20.
- In 8 of the 20 probes an answer reached the limit of 256 tokens (`probes_truncated` in
  the report). After this run a line for this was added to the screen. Here it would say:
  `Note: 8 of 20 probes had answers that were cut, at --max-tokens or at the context length.
  Only the text up to the cut was compared.` In 5 of them, probes 2, 4, 11, 15 and 17, it was
  the second-turn answer. There `same` covers only the part up to the limit. Raise it
  with `--max-tokens`. Probe 9 was not cut.
- `median prompt time`: a hint only.
- `GPU or CPU: (fill in)`: the command does not fill this in. Do it before you share the
  block.

### What one run does not show

- How often this happens with other models, sizes, precisions or computers.
- Which of the two answers is better.
- That the cache is the only cause. See "What it cannot conclude".

## Results

| Exit | Verdict | Meaning |
|---|---|---|
| 0 | `no_difference_detected` | At least 80% of the probes were valid and no valid probe differed. |
| 1 | `divergence` | At least one valid probe gave a different answer on the warm path. |
| 2 | `no_verdict_reuse_not_reported` | The server did not report reuse, or only numbers that cannot be right. Observations only. |
| 2 | `no_verdict_too_few_valid_probes` | For example, the server reported no reuse on the warm path. |
| 2 | `no_verdict_setup_changed` | The server version, loaded size, GPU share or context length changed during the run. The version is read before the first and after the last probe. The report holds the first and the changed values. |
| 2 | `no_verdict_other_model` | A reply of the server named another model than the one asked for. |
| 2 | `no_verdict_every_probe_failed` | No probe completed. The probe lines give the reason. |
| 2 | no verdict name, no report | The command could not start, could not write the report, met a remote model or failed itself. |

A probe is valid when each request repeats, the warm request reused the first
turn and its answer, and the cold request reused nothing. A probe is not valid if a reply
names another model than `--model`. `NAME` and `NAME:latest` are the same model here, and so
are `NAME:TAG` and `registry.ollama.ai/library/NAME:TAG`. A reply without a name is accepted.

Without a verdict the counts in the block for sharing can still look like a clean result. So
the block then has one more line with the name of the verdict.

If the server loaded the model with another context length than `--num-ctx`, the command says
so. The value is in the report under `loaded`.

## What it cannot conclude

- The cold path also uses a freshly started model process. A difference shows
  that warm and cold requests disagree. It does not prove that cache reuse is
  the only cause.
- No difference on these probes does not mean that no request can differ.
- Prompt times are printed as a hint. Timing does not prove reuse.
- The command sends temperature 0, a fixed seed and no repeat penalty. In Ollama's
  source the default temperature is 0.8, and the default repeat penalty is 1.1 in
  0.32.6 and 1.0 (off) in 0.40.25. A model file can set other values. An application
  with other settings can behave differently.
- Other traffic on the server can disturb a run.

The report file holds every answer. Keep it private if your conversations are. The command
goes to the address in `--base-url` directly. It does not use a proxy, also if `http_proxy` is set.
