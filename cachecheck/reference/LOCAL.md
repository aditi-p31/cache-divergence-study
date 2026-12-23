# Check a local server: details

New here? Start with the [short guide](../LOCAL.md).

`llm-cachecheck-local` sends the CacheCheck conversations to a server on your own
computer. It compares the answer to the second turn on two paths:

- **Warm.** The model stays loaded after the first turn.
- **Cold.** The server drops its state first. With Ollama the model is unloaded, and the
  command waits until Ollama no longer lists it. Then it sends the same request.

**First ask if a verdict is possible on your server.** This takes one short exchange:

```sh
llm-cachecheck-local --model TAG --preflight                                     # Ollama
llm-cachecheck-local --runtime openai-compatible --base-url http://127.0.0.1:1234 \
  --model MODEL --unload-call lmstudio --preflight                               # LM Studio
```

The first line of its output is `First check: yes.`, `First check: not clear.` or `First check: no.` It exits
2 for "no" and 0 for the other two, and says what to do next. See [The first check](#the-first-check).
[Install it](#install-it) first. For the MLX LM server and ten others see
[Other local servers](#other-local-servers). **Only Ollama and `llama-server` of llama.cpp were ever run for
real.**

## What was run

These are all real runs. They were made on the maintainer's side, on one Mac with Apple Silicon (macOS),
with one small model (`qwen2.5-coder:0.5b-instruct-q4_K_M`, 398 MB), built-in probes and the default settings.
A first check is a run with `--preflight`.

| Date | Server | `--runtime` | Reports reused tokens | Result |
|---|---|---|---|---|
| 2026-12-21 | Ollama 0.32.6 | `ollama` | No | 20 probes: `NO VERDICT`, exit 2 |
| 2026-12-21 | Ollama 0.40.25 | `ollama` | Yes | 20 probes: 19 valid, 1 of these differed. Verdict `divergence`, exit 1. There was no second test yet |
| 2026-12-22 | Ollama 0.40.25 | `ollama` | Yes | 5 probes with `--markdown` and `--junit`: 4 valid, 0 differed, exit 0 |
| 2026-12-22 | Ollama 0.40.25 | `ollama` | Yes | The same with `--no-text`: 4 valid, 0 differed, exit 0 |
| 2026-12-22 | Ollama 0.40.25 | `ollama-openai` | Yes | First check: a verdict is possible, exit 0. 121 of 121 tokens reused, 0 on the cold requests |
| 2026-12-22 | Ollama 0.40.25 | `ollama` | Yes | First check: the same answers and numbers, exit 0 |
| 2026-12-22 | Ollama 0.40.25 | `ollama-openai` | Yes | 5 probes: 4 valid, 0 differed, exit 0 |
| 2026-12-22 | Ollama 0.40.25 | `ollama` | Yes | 5 probes: 4 valid, 0 differed, exit 0. Token counts and answers equal those of the run before |
| 2026-12-22 | Ollama 0.40.25 | `ollama` | Yes | 9 probes: 8 valid, 1 differed (probe 9). The second test confirmed it. Verdict `divergence`, exit 1 |
| 2026-12-22 | `llama-server` of llama.cpp, build b10434 | `openai-compatible`, no cold path | Yes | First check: a verdict is not possible without a cold path, exit 2 |
| 2026-12-22 | `llama-server` of llama.cpp, build b10434 | `openai-compatible` with `--cold-command` | Yes | First check: a verdict is possible, exit 0 |
| 2026-12-22 | `llama-server` of llama.cpp, build b10434 | `openai-compatible` with `--cold-command` | Yes | 5 probes: 4 valid, 0 differed, exit 0 |

The cold command was the [restart script](#three-ways-to-a-cold-request) of this guide, and no cold path failed.
Only `llama-server` was run, and no other program that is built on llama.cpp.

No other version, model, computer or server was tried. Not tried on a real server: the presets `lemonade` and
`tabbyapi`, `--unload-call`, `--extra-body`, `--key-env`, `--allow-remote`, a `--hit-tolerance` above 1, a
second test that does not confirm a difference, models that send thinking text, and remote tags.

After the runs in the table the first check got its three outcomes, its first conversation got the full
`--max-tokens` (before, its answers were cut at 64 tokens), and the report got the fingerprint of the server. The
steps of 2026-12-22 were then run once more with that code, on the same two servers, with the same results as in
the table. The first check said "yes" on Ollama through both APIs and on `llama-server` with the cold command (300
of 300 tokens reused, 0 on the cold requests), and "no" on `llama-server` without a cold path. The 9 probes on
Ollama gave the same finding again: probe 9 differed and the second test confirmed it. The block for sharing
showed `fp_ollama` for `ollama-openai` and `b10434-7e4c0a968` for `llama-server`.

**"Not clear" was seen on one real server**, on 2026-12-22 on `llama-server` b10434, started with a context
length of 256 tokens (`-c 256`). One conversation fitted: 112 of about 112 tokens were reused. One request was
refused with HTTP 400, because its prompt was longer than the context. The exit code was 0. The full run with `--n 3
--no-preflight` then had 1 valid probe of 3 and ended with `no_verdict_too_few_valid_probes`, exit 2. On Ollama
0.40.25 with `--num-ctx 128` every request was refused, and the first check said "no". Both runs were made with an
earlier state of this code, which did not yet name the context length in its advice.

**The messages for a first visit were then tried on the same two servers**, also on 2026-12-22, with a later state
of this code:

- Ollama 0.40.25: no server at the address, an address without `http://`, a tag that is not there, three runs in one
  folder (three reports were left), `--num-ctx 128` (the advice names `--num-ctx`), and answers cut by
  `--max-tokens 8`. After Ctrl-C behind the second of 9 probes there was a report with 7 probes as not run, exit 2, and
  no model was loaded one second later. When the server was stopped behind the second of 12 probes, the run stopped
  early after probe 5, exit 2.
- `llama-server` b10434: the two warnings about a model name, with and without `--alias`, Ctrl-C behind the second of 9
  probes, and "not clear" again with `-c 256`, now with the advice on the context length and both numbers. In a later
  run on the same day, started without `--alias`, the folder of the model file was in no output: the screen, standard
  error, the report, the Markdown file and the JUnit file had only the file name, with the words that say so. That
  held with `--model` as another name, with `--model` as the full path, and for the first check alone.

**All these runs were made with earlier states of this code.** What changed after them was tried only against stand-in
servers: a reply that names another model than `--model` ends the run without a verdict (in the runs above it was a
warning), a full run with the runtime `ollama` no longer starts with the first check, no request goes through a proxy,
a reply that is sent twice is refused, and no file is replaced that is not an earlier report.

Everything that is not named here was tested only against stand-in servers in the `test_*.py` files. That holds for
Ctrl-C during the first check, during the second test and while the cold command runs, for a server that hangs, for
`--no-early-stop`, and for the line that says how many second tests were not run. A path was cut to its file name on
one real server only, the `llama-server` above.

In both runs of 2026-12-21:

- No request failed, so the unload request and the wait on `/api/ps` worked in all
  20 probes.
- All 20 probes were repeatable: the two warm runs agreed, and so did the two cold runs.
- The loaded size, GPU share and context length stayed the same. The command checks
  them after every reply.

On 0.40.25 the default `--hit-tolerance 1` fitted 19 of the 20 probes. Probe 5 fell short. It also did so in
the runs of 2026-12-22 that had it, on both servers with the same numbers: 148 tokens reused, about 192 needed.

## Install it

This command is not in `llm-cachecheck` 0.7.0 on PyPI. Install it from a copy
of this repository that has `cachecheck/local_runtime.py`.

Get the repository, make a virtual environment and install into it:

```sh
git clone https://github.com/aditi-p31/cache-divergence-study
cd cache-divergence-study
python3 -m venv cachecheck-env
. cachecheck-env/bin/activate        # Windows: cachecheck-env\Scripts\activate
python3 -m pip install ./cachecheck
```

Or in one line, without a clone:

```sh
python3 -m pip install "https://github.com/aditi-p31/cache-divergence-study/archive/REF.zip#subdirectory=cachecheck"
```

Put a commit, a branch or a tag in place of `REF`. It must hold the file `cachecheck/local_runtime.py`. The
release of 0.7.0 does not. This one-line install was not run by us.

**On a network without internet access,** build the package once on a computer that has the repository, and
carry the one file over. It needs no other package:

```sh
python3 -m pip wheel --no-deps --wheel-dir wheels ./cachecheck      # gets the build tool hatchling from the internet
python3 -m pip install --no-index wheels/llm_cachecheck-*.whl       # on the other computer
```

An install with `--no-index` into a new virtual environment was done on 2026-12-22 on macOS, with
Python 3.9.6 and 3.12.13. That file was built with `uv build`, not with `pip wheel`.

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

`--out` names the report file (default `cachecheck_local_report.json`). With `--out`, `--markdown` or `--junit` an
earlier report of this command is replaced, once the new one is complete, and the line "Report written to" says so.
Without `--out` an earlier report is kept under a name with its own date, such as
`cachecheck_local_report.2026-12-22T160927Z.json`, and one line says so. Any other file that is not empty is
kept, also the one you give to `--probes`: the command stops with exit 2 before it sends anything.
If a file appears there during the run, it is kept too. The new report then stays beside it, and
the command prints its name.

`--max-tokens` limits an
answer (default 256), and `--seed` sets the seed (default 42). `--hit-tolerance` is the number of tokens by
which the reuse may fall short (default 1).

`--num-ctx` is the context length that the runtime `ollama` asks for (default 4096). Long conversations of your own
need a larger value. The command asks Ollama not to cut a prompt that is too long, so Ollama refuses it. For the
other runtimes the context length is set where the server is started. The command knows the message that Ollama
0.40.25 and `llama-server` b10434 send in this case, and then says what to raise. It does not know the text of another
server.

`--timeout` is the number of seconds to wait for one reply (default 300). It
includes the model load. Raise it for a large model that loads slowly.

**If the server stops answering, the run ends early.** This needs two things: at least two probes in a row timed out
or could not connect, and so many probes were lost that 80% valid probes can no longer be reached. The other probes are
then marked as not run, and a difference in them cannot be excluded. The exit code is the one that the full run would
have had if the server had stayed silent. It can differ in one case: a server that comes back. Then the full run could
still find a difference. Use `--no-early-stop` for a server that hangs for a while and comes back. The rule looks
only at the first test of the probes, not at the second tests.

**Ctrl-C** ends the run with a report. The probes that were not finished are marked as not run. The verdict is
`no_verdict_stopped_by_user`, exit 2, unless at least 80% of the probes were valid and a difference already counted.
Then it is `divergence`, exit 1, as with the hosted command. Ollama's model is unloaded as at every end. Your cold
command is ended too, so look if your server is still running. If second tests were still needed, the output says how
many of them were not run. `--preflight` then says `First check: stopped.` and
exits 2.

The command stops before it sends a conversation if Ollama lists the tag as a
remote model. It also stops at the first reply that says it came from one.

The command unloads the model before four of the six requests in each probe,
and once more at the end. The 20 built-in probes need about 80 model loads. Do
not run it on a server that other people or programs are using.

### The first check

`--preflight` makes only this check. With every runtime but `ollama` a full run starts with the same exchange. With
`ollama` a full run starts at once, so use `--preflight` before a long one.

The exchange is one first turn, one warm and one cold second turn. That is 3 requests and 2 model loads, with the settings of the full run. If that conversation is not
valid, up to two more follow with other probes. With a `--hit-tolerance` above 1 it tries three, unless one of the
first two ends the check. That is at most 9 requests and 6 model loads.

Before the first request one line on standard error says what is asked and how long one request may take. The check
answers:

1. Does the server answer in the expected shape?
2. Does it report reused prompt tokens, and how many of the expected ones on the warm path?
3. Does the cold path reuse nothing?

It has three outcomes:

| Outcome | When | `--preflight` | A full run |
|---|---|---|---|
| yes | Every conversation that it tried was valid | exit 0 | goes on |
| not clear | Anything else, for example a reuse of 0 or a short reuse | exit 0 | goes on with one warning line |
| no | One of the grounds below | exit 2 | does not start, exit 2, and the reports say why |

**"No" has a closed list of grounds.** In a full run each of them makes the probes that have it not valid:

- No reply of a conversation has a usable count of reused tokens. One such conversation is enough.
- In every conversation tried the count is missing in some replies, for example because the server leaves it out
  when it is 0.
- A cold request reused tokens although the cold path ran. This was so in every conversation tried.
- A request or the cold path failed in every conversation tried. If the first two fail, the third is the
  shortest one, in case the others are too long.
- The model or the setup changed between two requests, or a reply named another model. Then a full run has no verdict
  at all.
- No cold path was given. Then a full run has no verdict either.

**The check looks at up to three conversations.** If a ground shows in these but not in the others, it can stop
a run that would give a verdict. Examples are a server that leaves the count out only in the first conversation,
three conversations that are too long for the context length, and a server that fails only during its
first requests. If you think that this is so, use `--no-preflight`. That option skips the check and starts the full
run. With the runtime `ollama` leave out `--preflight`.

**"Not clear" is no finding about your server.** The check asks for a few replies and cannot foresee the 80%
rule of a full run. It names the causes that it knows and how to tell them apart:

- **The cache is off.** The reuse is then 0 in every conversation, also in a long one. The check names this cause
  only if no conversation that it tried reused a token on the warm path.
- **The server keeps its cache in blocks.** It then reuses only whole blocks, so the reuse falls short by up to
  the block size minus 1, and a conversation shorter than a block shows 0. Set `--hit-tolerance` to the block size
  minus 1, from the settings of your server.
- **The answers are short, or the model sends thinking text.** The reuse then ends near the end of the first
  prompt. It must reach into the first answer.
- **The tolerance does not fit the server.** Compare it with the block size minus 1.
- **A reply is not complete.** It has no finish reason, one other than `stop` and `length`, or no token counts. A
  probe with such a reply is not valid.
- **The cold path does not always work, or a request failed.** The report of the full run shows which.

The check does not compare answers, and it does not see if they repeat. So a full run can end without a
verdict also after "yes". `test_local_servers.py` runs 300 made-up servers with and without the check, and no
verdict (exit 0 or 1) is lost or changed there. Each of these servers treats all conversations by the same rules. A
real server may not.

With `--preflight` no report file is written. After "yes" and "not clear" it also prints what the full run
would cost.

This is from a stand-in that behaves like Ollama 0.32.6, **not from a real run**:

```
1. Does the server answer in the expected shape? Yes.
2. Does it report reused prompt tokens? No. No reply has a usable count (field prompt_eval_cached_count).
3. Does the cold path reuse nothing? Not known.
A verdict is NOT possible on this server as it is set up now.
```

### A difference must come back

If a valid probe differs, it is tested once more: two new warm requests and two new cold ones, each after a
first turn as before. It counts only if the second test is valid and gives the same warm answer and the
same cold answer again. If no difference comes back, the run ends with exit 2.

This adds nothing if no probe differs. At most it doubles the run. The first lines of a run say how many
model loads it can add. These lines and the result of the first check go to standard error. `--no-confirm`
switches the second test off,
and `--confirm` is the default.

**Exit 1 can still be chance** if the answers of your server vary by themselves, and more probes make that more
likely. See [Chance](#chance).

### Chance

A server whose answers vary by themselves can give one answer on both warm requests and another on both cold
ones, and then the same two again in the second test, with no link to the cache. If each answer varies
independently of the others, exit 1 comes from chance alone in at most this share of runs:

| Probes whose answer varies | With the second test | With `--no-confirm` |
|---|---|---|
| 1 | 0.8% | 12.5% |
| 5 | 3.8% | 48.7% |
| 20 | 14.5% | 93.1% |
| 50 | 32.4% | 99.87% |
| 100 | 54.4% | over 99.9% |

These are the largest shares. They hold for two answers that are equally likely. If one of the two comes in
only 20% of the requests, the share for 20 probes is 2.6%, and for 5% it is 0.02%. A probe whose answer is steady
adds nothing. The numbers are from a formula: 2 x p^4 x (1 - p)^4 for one probe, where p is how often one of the
answers comes. A test runs the command on all 256 orders of two answers in one probe, and 2 of them give
exit 1. No real server was measured. If the answers depend on each other, for example because the server changes
slowly, the share can be larger.

So look at the probes that did not repeat ("did not repeat" in the report). If there are many, the server varies
by itself, and exit 1 says little. For a gate use few probes, such as `--n 5`, and run a divergence again
before you act on it.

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

## Other local servers

`--runtime` can also be `openai-compatible`, for a server on your own computer that answers
`POST /v1/chat/completions`. **Of the servers in this table only the last one was run**, Ollama 0.40.25 on
2026-12-22. The other cells were made only from the servers' own pages and source files, read on 2026-12-22. The numbers lead to the [pages](#pages). A row
says what these pages say about one version. Your version can be another one, and `--preflight` tells you
in one short exchange.

For **llama.cpp, vLLM and SGLang** do not use this command. Use `llm-cachecheck`, see
[Run it](README.md#run-it) in the main guide. One `llama-server` was run here only to try `--runtime openai-compatible`
and `--cold-command` on a real server other than Ollama.

| Server | Does a reply report reused prompt tokens? | Documented call to unload or reload | What this command can give | Command to try first | Run by us |
|---|---|---|---|---|---|
| LM Studio [1] | The page does not say | `POST /api/v1/models/unload`. A request loads the model again if Just-In-Time loading is on | A verdict only if your version sends one of the fields below. The pages do not name one. If it sends none, observations only | `llm-cachecheck-local --runtime openai-compatible --base-url http://127.0.0.1:1234 --model MODEL --unload-call lmstudio --preflight` | not run |
| MLX LM server [2] | Yes by the source, also when it is 0: `usage.prompt_tokens_details.cached_tokens`. The guide of the server does not list it | The page does not say | A verdict, with a cold command | `llm-cachecheck-local --runtime openai-compatible --base-url http://127.0.0.1:8080 --model MODEL --cold-command "sh restart.sh SERVER ARGS" --preflight` | not run |
| LocalAI [3] | Only when it is above 0, by the source: `usage.prompt_tokens_details.cached_tokens` | `POST /backend/shutdown` | Observations only. A cold request never says 0, so it proves nothing | `llm-cachecheck-local --runtime openai-compatible --base-url http://127.0.0.1:8080 --model MODEL --preflight` | not run |
| Jan [4] | The page does not say | The page does not say | Observations only, as far as the page goes. The first check shows if it reports reuse | `llm-cachecheck-local --runtime openai-compatible --base-url http://127.0.0.1:1337 --model MODEL --preflight` | not run |
| KoboldCpp [5] | No. By the source, a chat reply has three counts and this is none of them | `POST /api/admin/reload_config`, if started with `--admin`. By the source, a folder given with `--admindir` must exist. Without that option the program uses its own folder | Observations only | `llm-cachecheck-local --runtime openai-compatible --base-url http://127.0.0.1:5001 --model MODEL --preflight` | not run |
| TabbyAPI [6] | Yes by the source: `usage.prompt_tokens_details.cached_tokens` and `timings.cache_n`. It is also 0 if the engine gives no number | `POST /v1/model/unload` and `POST /v1/model/load` | A verdict. Preset | `llm-cachecheck-local --runtime tabbyapi --model MODEL --key-env NAME --preflight` | not run |
| llamafile [7] | Yes: `timings.cache_n` in the example reply | The page does not say | A verdict, with a cold command | `llm-cachecheck-local --runtime openai-compatible --base-url http://127.0.0.1:8080 --model MODEL --cold-command "sh restart.sh SERVER ARGS" --preflight` | not run |
| Docker Model Runner [8] | The page does not say | The command `docker model unload MODEL` | A verdict only if your version sends one of the fields below. If not, observations only | `llm-cachecheck-local --runtime openai-compatible --base-url http://127.0.0.1:12434/engines --model MODEL --cold-command "docker model unload MODEL" --preflight` | not run |
| text-generation-webui [9] | No. By the source, a reply has three counts and this is none of them | `POST /v1/internal/model/load` | Observations only | `llm-cachecheck-local --runtime openai-compatible --base-url http://127.0.0.1:5000 --model MODEL --preflight` | not run |
| Lemonade [10] | Yes, when the engine reports it: `usage.prompt_tokens_details.cached_tokens`, `timings.cache_n` and `x_lemonade_context.cached_prompt_tokens` | `POST /v1/unload`. A chat request loads the model again | A verdict, if the engine reports it. Preset | `llm-cachecheck-local --runtime lemonade --model MODEL --preflight` | not run |
| GPT4All [11] | No. By the source, a reply has three counts and this is none of them | The page does not say | Nothing. By the source (`server.cpp`, lines 174 to 176) the server refuses the field `seed`, which this command always sends. Every request then fails | `llm-cachecheck-local --runtime openai-compatible --base-url http://127.0.0.1:4891 --model MODEL --preflight` | not run |
| Ollama, its OpenAI-compatible API [12] | Yes by the source of 0.40.25: `usage.prompt_tokens_details.cached_tokens`. The page of this API does not say | `keep_alive` 0 on Ollama's own API | A verdict. Preset | `llm-cachecheck-local --runtime ollama-openai --model TAG --preflight` | [run](#what-was-run) |

Put your own values in place of `MODEL`, `TAG`, `NAME` and `SERVER ARGS`. Use the model name that your
server lists at `/v1/models`. If the first check says yes or not clear, run the same command without
`--preflight`.

- **Your server may answer with another model.** The command compares the model name in every reply with `--model`.
  If they do not fit, the first check says "no", and a full run ends without a verdict. Use the name from the replies
  in `--model`, or give the model a name where you start the server. `llama-server` takes one with `--alias`. The
  command also looks for `--model` in the list at `/v1/models` and prints a warning if it is not there. On 2026-12-22
  `llama-server` b10434 listed only its own alias, answered a request for the model `nope` without an error, and named
  its own model in the reply.
- **A model name can be a path, and a path can hold your user name.** The command shows and stores only the file name,
  and says so. It does this for a name from the server and for `--model`, which still goes to the server as you typed
  it. On 2026-12-22 `llama-server` b10434, started without `--alias`, gave the full path of the model file in its list
  and in every reply. A name such as `org/name` is not taken for a path, and neither is `models/x.gguf`.
- **A reload can change the settings of your server.** Options that you gave when you loaded the model by hand
  can be lost at the first cold request. The run then measures another setup than yours, and the server stays that
  way. The command cannot see this, because every load of the run is alike. A cold command that restarts
  the server with your own options avoids it.
- **TabbyAPI:** its guide says that `config.yml` options do not apply to a load through the API, and this command
  loads the model that way. So context length, cache mode, GPU split and draft model from `config.yml` are lost,
  unless you name them in `use_as_default` (empty in the sample file) or put them in the `tabby_config.yml`
  of the model folder. Do that first, or use `--cold-command` with a restart. The command sends only the model
  name. The server keeps the changed settings after the run. `GET /v1/model/load_config?model_name=MODEL` shows
  what such a load uses [6]. The command prints a line about this when it starts.
- TabbyAPI needs its admin key for these calls, so `--key-env` names the variable that holds it.
- **Lemonade:** a chat request loads the model again with its saved options. Options that were only in your own
  `POST /v1/load` request, without `save_options`, are not among them [10].
- LM Studio takes the id of a loaded model. The command sends the value of `--model`. Its pages do not say
  which settings the model gets when a request loads it again.
- The command always sends `model`, `messages`, `stream` false, `temperature` 0, `seed` and `max_tokens`. Of the
  sources read, only GPT4All refuses one of these. The pages of Jan, llamafile and Docker Model Runner do not
  name `seed`. The source of TabbyAPI does not name it among its sampling fields.
- Docker Model Runner answers on this port only if you switched TCP access on.
- By its FAQ, Ollama's MLX engine keeps a cache on disk, also over a restart. A cold request may then
  report reuse. The setting to switch it off is `OLLAMA_KV_CACHE_DISK_SIZE=0` [12]. This was not run.

### The number of reused tokens

The command reads `usage.prompt_tokens_details.cached_tokens`, `timings.cache_n` and
`x_lemonade_context.cached_prompt_tokens`. A reply without any of them has no count. If two of them
disagree, or the count is larger than the prompt, the reply counts as one without a count. No other
field is read, and nothing is taken from the time a reply took.

A server may not send an earlier reply again. If the id, the time and the answer of a reply are those of an earlier
one, the request counts as failed. This works only with a server that gives its replies different ids.

### Three ways to a cold request

| Way | What it does | What it proves |
|---|---|---|
| `--unload-call NAME`, or a preset | Sends the documented unload call of `lemonade`, `lmstudio` or `tabbyapi` before each cold request | Nothing by itself. The cold request counts only if its reply reports 0 reused tokens |
| `--cold-command "PROGRAM ARG ..."` | Runs your own program before each cold request. It should restart or unload the server. Then the command waits until the server answers | The same. If your program did not restart anything, the reply shows reuse and the probe is not valid |
| neither | There is no cold path | Nothing. The result is always observations and exit 2, also if a reply reports 0 |

The program must not return before the old server has ended. If it returns earlier, the old server can still
answer, and the check then says that a cold request reused tokens.

The program is started without a shell. The text is split into words as a shell does it, and nothing is
expanded: `$HOME`, `*` and `;` stay as they are. Its output is not shown and not stored, because it can
hold a secret. The report holds a SHA-256 of the text, not the text. If the program ends with an error, or
does not end within `--cold-timeout` seconds (default 300), it counts as a failed cold path. The same
time holds for the wait until the server answers again.

A script that restarts any server that you start from a command line. Save it as `restart.sh`:

```sh
# Stops the server that this script started last time, then starts it again.
if [ -f server.pid ]; then
  kill "$(cat server.pid)"
  while kill -0 "$(cat server.pid)" 2>/dev/null; do sleep 0.1; done
fi
nohup "$@" > server.log 2>&1 &
echo $! > server.pid
```

Start the server with it once, then give the same line to the command. For the MLX LM server:

```sh
sh restart.sh mlx_lm.server --model MODEL --port 8080
llm-cachecheck-local --runtime openai-compatible --base-url http://127.0.0.1:8080 --model MODEL \
  --cold-command "sh restart.sh mlx_lm.server --model MODEL --port 8080" --preflight
```

Wait until the server answers before you run the second line. After each restart the command waits
by itself. The script was run for real with `llama-server` build b10434 on macOS, and a test runs it with a
stand-in server. It was not run with MLX or on Windows.
`server.log` holds what your server writes, and that can include prompts.

### Presets

A preset fills in the port and the unload call. Each was built from the documentation and the source
of the server. `ollama-openai` was run with Ollama 0.40.25. **`lemonade` and `tabbyapi` were tested against a
stand-in only.**

| Preset | Default address | Unload |
|---|---|---|
| `ollama-openai` | `http://127.0.0.1:11434` | As the default `ollama`, with the same checks on `/api/ps`. Only the chat request goes to the OpenAI-compatible API |
| `lemonade` | `http://127.0.0.1:13305` | `POST /v1/unload` |
| `tabbyapi` | `http://127.0.0.1:5000` | `POST /v1/model/unload`, then `POST /v1/model/load` with only the model name. **Options from `config.yml` can be lost**, see the notes above |

There is no preset for LM Studio, because its pages do not name a field for reused tokens.

### Options for these servers

- `--extra-body JSON` adds fields to each chat request, for example a field of your server that turns
  thinking off. It cannot change the fields that this command sets. The report holds these fields, or
  only their names with `--no-text`.
- `--key-env NAME` reads a key from that environment variable. The key is sent only to your server. It
  is not printed, and it is replaced if a reply repeats it. It needs at least 8 characters.
- `--base-url` must be on this computer. Another address is refused, because the command unloads the model
  many times and is meant for a server that only you use. `--allow-remote` lifts this. With a key the remote
  address must then use https. The rule does not hold for the runtime `ollama`.
- `--num-ctx` and `--no-think` are only for the runtime `ollama`. The OpenAI-compatible API of Ollama
  cannot set the context length [12]. A comparison with the runtime `ollama` can therefore use another one.

At the end the command does not unload the model of these servers, except with `ollama-openai`. They stay as
the last request left them.

## A real run, line by line

This is the screen output of the run on Ollama 0.40.25. It took 231 seconds. The
probes are the built-in ones, with made-up content. The server ran on a spare port.
The command was run from a copy of the folder `cachecheck/`, without an install. It was made
before the second test was added. Today probe 9 is tested once more, and the verdict depends on that. The lines after the
probes now also show one changed answer, what was asked and what to do next. In a run of
the first 9 probes on 2026-12-22 the screen then said `probe  9/9, second test: CONFIRMED, the same two answers again`:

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

1 of 19 answers differed with the cache in use.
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
- `1 of 19 answers differed`: probe 5 is not in this count. A verdict without a difference
  would need at least 16 valid probes of 20.
- In 8 of the 20 probes an answer reached the limit of 256 tokens (`probes_truncated` in
  the report). After this run a line for this was added to the screen. Here it would say:
  `Note: 8 of 20 probes had answers that were cut, at --max-tokens or at the context length.
  Only the text up to the cut was compared.` In 5 of them, probes 2, 4, 11, 15 and 17, it was
  the second-turn answer. There `same` covers only the part up to the limit. Raise it
  with `--max-tokens`. Probe 9 was not cut.
- `median prompt time`: a hint only. This line appears only with the runtime `ollama`. The other runtimes
  read no time from the replies, and their report has null for both medians.
- `engine build`: with the other runtimes it can also show a fingerprint, "reported by the server, not
  checked". That is the field `system_fingerprint` of the replies. `llama-server` put its build there
  (`b10434-7e4c0a968`). It is no product name, so fill in the engine and its version yourself.
- New since this run: if they apply, the block also has the number of probes that differed once and were not confirmed,
  of second tests that were not run, of probes with cut answers and of probes that were not run, and the model name in
  the replies. Before the counts the screen shows one changed answer beside the one without the cache, and what was asked.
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
| 1 | `divergence` | At least one valid probe gave a different answer on the warm path, and the second test gave the same two answers. |
| 2 | `no_verdict_difference_not_confirmed` | A valid probe differed in the first test, and no difference was confirmed. |
| 2 | `no_verdict_first_check_failed` | The first check ended with "no". The full run was not started. |
| 2 | `no_verdict_no_cold_path` | No unload call and no cold command was given. Observations only. |
| 2 | `no_verdict_reuse_not_reported` | The server did not report reuse, or only numbers that cannot be right. Observations only. |
| 2 | `no_verdict_too_few_valid_probes` | For example, the server reported no reuse on the warm path. |
| 2 | `no_verdict_setup_changed` | The server version, loaded size, GPU share or context length changed during the run. The version is read before the first and after the last probe. With the other runtimes: the model name or fingerprint in the replies. The report holds the first and the changed values. |
| 2 | `no_verdict_other_model` | A reply of the server named another model than the one asked for. |
| 2 | `no_verdict_every_probe_failed` | No probe completed. The probe lines give the reason. |
| 2 | `no_verdict_stopped_by_user` | You pressed Ctrl-C. The report has the probes that were finished. |
| 2 | no verdict name, no report | The command could not start, could not write the report, met a remote model or failed itself. |

A probe is valid when each request repeats, the warm request reused the first
turn and its answer, and the cold request reused nothing. A probe is not valid if a reply
names another model than `--model`. `NAME` and `NAME:latest` are the same model here. With Ollama so
are `NAME:TAG` and `registry.ollama.ai/library/NAME:TAG`. Of a path only the file name has to fit, unless `--model`
is a path too. A reply without a name is accepted.

With `--preflight` the exit code is 0 for "yes" and "not clear", and 2 for "no".

Without a verdict the counts in the block for sharing can still look like a clean result. So
the block then has one more line with the name of the verdict.

If Ollama loaded the model with another context length than `--num-ctx`, the command says
so. The value is in the report under `loaded`.

## What it cannot conclude

- The cold path also uses a freshly started model process. A difference shows
  that warm and cold requests disagree. It does not prove that cache reuse is
  the only cause.
- Exit 1 can be chance if the server varies by itself, also after the second test. See [Chance](#chance).
- No difference on these probes does not mean that no request can differ.
- Prompt times are printed as a hint. Timing does not prove reuse.
- The command sends temperature 0 and a fixed seed. Only the runtime `ollama` also switches the repeat
  penalty off. The other runtimes send no such field, so the penalty of your server or model applies. In Ollama's
  source the default temperature is 0.8, and the default repeat penalty is 1.1 in
  0.32.6 and 1.0 (off) in 0.40.25. A model file can set other values. An application
  with other settings can behave differently.
- Other traffic on the server can disturb a run.

The report file holds every answer. Keep it private if your conversations are, or use `--no-text`. The command
goes to the address in `--base-url` directly. It does not use a proxy, also if `http_proxy` is set.

## The report

Every request of both tests is in the JSON report, under `turn1`, `cache_path` and `recompute_path` of each
probe, with `prompt_tokens`, `completion_tokens`, `cached_tokens`, `finish_reason` and the answer. The second
test of a probe has the same fields under `second_test`, with a `status`: `confirmed`, `no_difference`,
`other_answers`, `not_valid`, `failed`, or `not_run` if the run stopped before it. `probes_diverged` counts the confirmed probes, and
`probes_differed_first` those that differed in the first test.

`preflight` holds the first check, with its `outcome`: `yes`, `no` or `not clear`. If the replies carried a
`system_fingerprint`, `server` has it as `fingerprint_reported_not_checked`, and `reported_fingerprint_constant` is
false if it changed. The model name of the replies is there as `model_reported_not_checked`. If it was a path, the
report has only the file name, and `model_reported_was_path` is true. `model_was_path` says the same of `model`.
A path that the command recognises in an error message of the server is removed too. A path in such a message is not always
recognised, so read the message before you share it. Answers, `--extra-body` and the address of the server are
written as they are.

`client` has the operating system and its release, the machine type and the Python version of the computer that ran the
command. That is not always the computer of the server. `date_utc` is the time the report was written, not the start.
`stopped` says why a run ended early, and `not_run_probes` lists the probes that were left.

In each probe `telemetry_unknown` is true if a reply lacks a token count, or gives 0 for the prompt or the answer.
`inconsistent_comparison` is true if the numbers or finish reasons of its requests do not fit together, so that the answers cannot be compared. `problems` says why.

To repeat a run, take these fields: `model`, `runtime` and `base_url` for the options of the same names,
`probes_planned` in `summary` for `--n`, and from
`settings` `max_tokens`, `seed`, `hit_tolerance`, `timeout`, `no_think`, `num_ctx`, `extra_body` and
`cold_timeout`. With `--no-text`, `extra_body` holds only the names of the fields, so note the values yourself.
If `model_was_path` is true, note the path yourself.
A `cold_path` of `call: lmstudio` stands for `--unload-call lmstudio`. `confirm` is false after `--no-confirm`. `probe_id` names the probes. The built-in ones are fixed
in a version, and for your own you need the file. `probe_file_sha256` shows if it is the same one. The
report does not hold the name of the variable with the key. Of the cold command it holds only the SHA-256.

## In a pipeline

- `--no-text` puts a hash and the length of each answer in the report in place of its text. If the
  server refuses a request, only the HTTP status is shown.
- `--markdown FILE` also writes a short summary, and `--junit FILE` a JUnit XML file with one test case
  for each probe. Neither holds text of a prompt or an answer.
- The JSON report has `outcome`: `no_difference_detected`, `divergence` or `inconclusive`. `verdict`
  still says which kind of no verdict it was. Its schema is
  [local-report.schema.json](../examples/ci/local-report.schema.json).

These options were also run on Ollama 0.40.25 on 2026-12-22, and `--markdown` and `--junit` with `llama-server` too.
See [What was run](#what-was-run). The [CI page](CI.md) has
a GitHub action, an example workflow and a gate for a server of your own.

## Pages

All read on 2026-12-22. Source files are at the commit in the address.

1. https://lmstudio.ai/docs/developer/openai-compat/chat-completions,
    https://lmstudio.ai/docs/developer/rest/unload and
    https://lmstudio.ai/docs/developer/core/headless
2. https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/SERVER.md,
    https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/server.py
3. https://github.com/mudler/LocalAI/blob/69dd0fcf3dc9fe643536a5ae51282de519a9040a/core/schema/openai.go,
    https://github.com/mudler/LocalAI/blob/69dd0fcf3dc9fe643536a5ae51282de519a9040a/core/http/endpoints/openai/chat_emit.go,
    https://github.com/mudler/LocalAI/blob/69dd0fcf3dc9fe643536a5ae51282de519a9040a/docs/content/administration/backend-monitor.md
4. https://github.com/janhq/jan/blob/49a84bdeaebdfc0f36c00f252eb638f516a48432/docs/src/pages/docs/desktop/api-server.mdx
5. https://github.com/LostRuins/koboldcpp/blob/00dea5044eb0597ec00b1304f1339e6c9ab9e258/koboldcpp.py and
    https://lite.koboldai.net/koboldcpp_api.json
6. https://github.com/theroyallab/tabbyAPI/blob/29d9c46a5b7d7fdc98ba4947ecbc961a7c14c212/docs/03.-Usage.md,
    https://github.com/theroyallab/tabbyAPI/blob/29d9c46a5b7d7fdc98ba4947ecbc961a7c14c212/docs/02.-Server-options.md,
    https://github.com/theroyallab/tabbyAPI/blob/29d9c46a5b7d7fdc98ba4947ecbc961a7c14c212/config_sample.yml,
    https://github.com/theroyallab/tabbyAPI/blob/29d9c46a5b7d7fdc98ba4947ecbc961a7c14c212/common/sampling.py,
    https://github.com/theroyallab/tabbyAPI/blob/29d9c46a5b7d7fdc98ba4947ecbc961a7c14c212/endpoints/OAI/types/common.py,
    https://github.com/theroyallab/tabbyAPI/blob/29d9c46a5b7d7fdc98ba4947ecbc961a7c14c212/endpoints/core/router.py
7. https://github.com/mozilla-ai/llamafile/blob/a8022388d26e25ec7f7d4bd34a020662ac16a250/docs/quickstart.md,
    https://github.com/mozilla-ai/llamafile/blob/a8022388d26e25ec7f7d4bd34a020662ac16a250/docs/api.md
8. https://docs.docker.com/ai/model-runner/api-reference/ and
    https://docs.docker.com/reference/cli/docker/model/unload/
9. https://github.com/oobabooga/text-generation-webui/blob/c93f8871239550de2ccfe1e95d469aa82616f07e/docs/12%20-%20OpenAI%20API.md,
    https://github.com/oobabooga/text-generation-webui/blob/c93f8871239550de2ccfe1e95d469aa82616f07e/modules/api/completions.py
10. https://github.com/lemonade-sdk/lemonade/blob/9512ff57e27a884f94bbb76a4b066b5acd27339b/docs/api/openai.md,
    https://github.com/lemonade-sdk/lemonade/blob/9512ff57e27a884f94bbb76a4b066b5acd27339b/docs/api/lemonade.md,
    https://github.com/lemonade-sdk/lemonade/blob/9512ff57e27a884f94bbb76a4b066b5acd27339b/docs/api/README.md
11. https://docs.gpt4all.io/gpt4all_api_server/home.html and
    https://github.com/nomic-ai/gpt4all/blob/b666d16db5aeab8b91aaf7963adcee9c643734d7/gpt4all-chat/src/server.cpp
12. https://github.com/ollama/ollama/blob/v0.40.25/openai/openai.go,
    https://github.com/ollama/ollama/blob/v0.40.25/docs/api/openai-compatibility.mdx,
    https://github.com/ollama/ollama/blob/v0.40.25/docs/faq.mdx
