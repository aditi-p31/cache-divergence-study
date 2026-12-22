# Check a hosted model with your own key

A hosted model can read the start of your prompt from a prompt cache. `llm-cachecheck-hosted`
finds out, on your own prompts, whether the answer on a cache hit differs from the answer on a
miss. It sends the same request several times with your key. It gives a verdict only where the
provider's own usage numbers show which call read the cache.

**Read this first.** Many hosted models do not repeat their own answers. Two misses that agree can
be chance, above all when the answers are short, such as yes or no.

- Exit 1 shows that in at least one probe all misses gave one answer and all hits gave another. It
  does not show that the cache is the cause, and it can be chance. At the default settings that is
  not rare: up to 23% of runs if two of the five prompts have an answer that varies.
- For a gate in CI use `--n 10 --repeats 5` and act only on exit 1. By the formula in
  [Chance](#chance), chance alone then gives exit 1 in at most 0.6% of runs, or about 1 in 170. This
  holds for calls that vary independently of each other, however many of the prompts vary.
- Exit 2 means no finding. It is not a pass.

**This version was built from the providers' documentation and tested against stand-in servers.
It has not been run against a real provider. This stays true until a real run is added below
this line.** The commands of a first real run are in
[examples/hosted/FIRST_REAL_RUN.md](examples/hosted/FIRST_REAL_RUN.md).

## Install it

This command is not in `llm-cachecheck` 0.7.0 on PyPI. Install it from a copy of this
repository that has `cachecheck/hosted.py`. In the repository root, run:

```sh
python3 -m pip install ./cachecheck
```

It needs Python 3.8 or newer and no other package. Without an install, use
`python3 hosted.py` in the folder `cachecheck/` in place of `llm-cachecheck-hosted`.

## Try it without a key and without cost

Use two terminals in the folder `cachecheck/`. The first serves a stand-in for the Anthropic
API that gives a different answer on a cache hit:

```sh
python3 test_hosted.py anthropic 8099 differs
```

In the second, use a made-up key:

```sh
export STAND_IN_KEY=not-a-real-key
llm-cachecheck-hosted --provider anthropic --model made-up --base-url http://127.0.0.1:8099 \
  --key-env STAND_IN_KEY --n 1 --pause 0 --yes
```

It prints the plan, then these lines and a summary, and exits 1. A piece of each answer is
shown, never more than 40 characters:

```
probe  1/1: DIFFERENT (from character 32; hits read 4562 and 4562 of 4563 tokens, misses read 0)
    miss: t is 4563 and the check is done.
    hit:  t is 4563 but one line needs a second lo
```

The summary also says that this can be chance and what to run next. The kind `misses-vary` in place
of `differs` shows what you see when only the misses vary: exit 2, the counts, and what to do next.
`--dry-run` is the other free way: it prints the plan and opens no connection.

## Which providers

| `--provider` | How it gets a hit | How it gets a miss | Result |
|---|---|---|---|
| `anthropic` | `cache_control` in the request | Leaves `cache_control` out | Verdict |
| `openai-chat`, `openai-responses` | `prompt_cache_options.mode` is `implicit` | Mode `explicit` with no marked breakpoint. GPT-5.6 and later | Verdict |
| the same with `--miss-by key` | Same `prompt_cache_key` again | A new `prompt_cache_key`. For older models. OpenAI does not promise a miss | Verdict only if the usage numbers show the misses |
| `azure` | As `openai-chat` | As `openai-chat`, on Standard deployments | Verdict |
| `bedrock`, Anthropic Claude models | A `cachePoint` after the last text | Leaves `cachePoint` out | Verdict |
| `bedrock`, every other model | Sends the request again | No miss that the numbers prove | Observations, exit 2 |
| `deepseek` | Same `user_id` again | A new `user_id` | Verdict |
| `gemini` | Sends the request again | **No way today** | Observations, exit 2 |
| `compatible` with `--isolation-field` | Same value in that field again | A new value in that field | Verdict |
| `compatible` without it | Sends the request again | No way | Observations, exit 2 |

`compatible` is for a Chat Completions service that reports cached tokens. These services
document the count `usage.prompt_tokens_details.cached_tokens`: OpenRouter, Groq, Together (on
some models `usage.cached_tokens`), Fireworks, xAI and Mistral. Of these, only for Fireworks did
we read of a request field that forces separate caches: `prompt_cache_isolation_key`.

None of them has been tested with this command. Only stand-ins have.

**Bedrock.** The page [4] says of Anthropic models that requests without cache controls are not
cached. It says no such thing of other models:

- Amazon Nova also reuses a cache on its own and does not report it in the usage numbers. A count
  of 0 is then no proof of a miss.
- OpenAI models on Bedrock cache on their own, and Converse has no explicit caching for them.
  The command sends them no `cachePoint`.
- Amazon Ergo-1.0 takes a `cachePoint` only in `system` and `tools`, not in messages, where this
  command puts it for other models. The command sends it none.

So only a Claude model gets a verdict. The command knows it by its model ID, such as
`anthropic.claude-haiku-5-5`, also with a region prefix or as an ARN that holds this ID. The ARN of
an application inference profile does not show the model, so it gives observations. If you know the
model behind the profile, state it. Then a Claude model gets a verdict, and the report says that you
stated the model and that nothing checked it:

```sh
llm-cachecheck-hosted --provider bedrock --region us-east-1 --model PROFILE_ARN \
  --profile-model anthropic.claude-haiku-5-5 --n 1 --dry-run
```

**Gemini.** The page [6] documents `cache_control: {"mode": "off"}` for Gemini 4. It turns off cache
writes for one request and still allows reads. It takes effect on 2027-01-12. From then on a second
miss may be possible. This version does not send the field, and `--extra-body` cannot set it. From
the same date cache writes on Gemini 4 cost 1.25 times the input rate.

## First run

Each block needs your key in the named variable. The first command sends nothing. The second
sends paid calls. "Largest spend" is the hard limit of that command with every retry used. The
plan also prints an estimate, which is far lower. There are no prices here, because they
change. Put the name of your model in place of `MODEL`.

**Anthropic.** Largest spend: 16 calls, 364,061 input tokens, 16,384 output tokens.

```sh
export ANTHROPIC_API_KEY=...
llm-cachecheck-hosted --provider anthropic --model MODEL --n 1 --dry-run
llm-cachecheck-hosted --provider anthropic --model MODEL --n 1 --yes
```

**OpenAI** (GPT-5.6 and later). Largest spend: 16 calls, 106,333 input tokens, 16,384 output
tokens. Use `openai-chat` for Chat Completions.

```sh
export OPENAI_API_KEY=...
llm-cachecheck-hosted --provider openai-responses --model MODEL --n 1 --dry-run
llm-cachecheck-hosted --provider openai-responses --model MODEL --n 1 --yes
```

**Azure OpenAI.** `MODEL` is the name of your deployment. Largest spend: 16 calls, 106,333 input
tokens, 16,384 output tokens.

```sh
export AZURE_OPENAI_API_KEY=...
export AZURE_ROOT=https://YOUR-RESOURCE-NAME.openai.azure.com/openai/v1
llm-cachecheck-hosted --provider azure --base-url "$AZURE_ROOT" --model MODEL --n 1 --dry-run
llm-cachecheck-hosted --provider azure --base-url "$AZURE_ROOT" --model MODEL --n 1 --yes
```

**Amazon Bedrock**, with a Bedrock API key. `MODEL` is the ID of an Anthropic Claude model. Any
other model gives observations and exit 2. Largest spend for a Claude model: 16 calls, 364,061 input
tokens, 16,384 output tokens.

```sh
export AWS_BEARER_TOKEN_BEDROCK=...
llm-cachecheck-hosted --provider bedrock --region us-east-1 --model MODEL --n 1 --dry-run
llm-cachecheck-hosted --provider bedrock --region us-east-1 --model MODEL --n 1 --yes
```

**DeepSeek.** Largest spend: 15 calls, 88,860 input tokens, 3,840 output tokens.

```sh
export DEEPSEEK_API_KEY=...
llm-cachecheck-hosted --provider deepseek --model MODEL --n 1 --dry-run
llm-cachecheck-hosted --provider deepseek --model MODEL --n 1 --yes
```

**Google Gemini.** Observations only, so it exits 2. Largest spend: 14 calls, 318,403 input
tokens, 14,336 output tokens.

```sh
export GEMINI_API_KEY=...
llm-cachecheck-hosted --provider gemini --model MODEL --n 1 --dry-run
llm-cachecheck-hosted --provider gemini --model MODEL --n 1 --yes
```

**Fireworks**, as an example of a compatible service. Largest spend: 15 calls, 88,860 input
tokens, 3,840 output tokens.

```sh
export FIREWORKS_API_KEY=...
export FIREWORKS_ROOT=https://api.fireworks.ai/inference/v1
llm-cachecheck-hosted --provider compatible --base-url "$FIREWORKS_ROOT" --key-env FIREWORKS_API_KEY \
  --isolation-field prompt_cache_isolation_key --model MODEL --n 1 --dry-run
llm-cachecheck-hosted --provider compatible --base-url "$FIREWORKS_ROOT" --key-env FIREWORKS_API_KEY \
  --isolation-field prompt_cache_isolation_key --model MODEL --n 1 --yes
```

One probe shows that the command works for you. It says little about the cache, because one probe can
differ by chance. For a result use `--n 10 --repeats 5`, or your own conversations with `--repeats 5`.

## Your own prompts

```sh
llm-cachecheck-hosted --provider anthropic --model MODEL --probes my_probes.jsonl --dry-run
```

The file has one conversation per line, in the format of `llm-cachecheck --probes`:

```json
{"id": "refund-policy", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}], "followup": "And for a gift?"}
```

The command first gets an answer to `messages`. The request that it compares holds `messages`,
that answer and `followup`. This request must be longer than the provider's minimum, or nothing
is cached. The plan says how many of your probes look too short.

For Anthropic, Bedrock and Gemini a system message must come first.

## What one probe does

| Miss by | Calls |
|---|---|
| Caching off | opening, miss, write, hit, miss, hit |
| A new cache | opening, miss and hit in one cache, miss and hit in another |
| No way | opening, then the same request three times |

`--repeats K` sets the number of misses and of hits, from 2 (default) to 5:

| Miss by | Calls for one probe | How K misses are made |
|---|---|---|
| Caching off: `anthropic`, `openai-chat`, `openai-responses`, `azure`, `bedrock` with Claude | 2 + 2K | Each miss leaves caching off. One call writes the cache that all K hits read |
| A new cache: `deepseek`, `compatible` with `--isolation-field`, `--miss-by key` | 1 + 2K | Each miss has a new value in the field and starts a cache. The hit after it reads that cache |
| No way: `gemini`, `compatible` without the field, `bedrock` with other models | 4 | Only one miss is possible. K above 2 is refused before anything is sent |

The misses are the baseline. If they differ from each other, the model does not repeat
itself, and a difference on a hit would say nothing. The same holds for the hits. A probe is
valid only if all of this is true:

- all K misses report 0 tokens read, and all K hits report more than 0;
- all K misses gave the same answer, and so did all K hits;
- the request, the reported model and the server fingerprint stayed the same;
- no answer is empty, and every answer ended normally or at the token limit.

A count that is absent is unknown. It is never taken as 0.

## How to read the result

The words and exit codes are those of `llm-cachecheck`. They are decided in this order:

| Step | Exit | Outcome | When |
|---|---|---|---|
| 1 | 2 | `inconclusive` | The model or the server fingerprint changed, or the provider has no miss that can be proven. |
| 2 | 2 | `inconclusive` | Less than 80% of the planned probes were valid, even if a valid probe differed. |
| 3 | 1 | `divergence` | In at least one valid probe the answer on a hit differed. |
| 4 | 2 | `inconclusive` | A call failed or the run stopped early. |
| 5 | 0 | `no_difference_detected` | Everything else: no valid probe differed. |

Step 2 is the rule of the CI mode of `llm-cachecheck`, `--share-only`: less than 80% valid coverage
"takes precedence over a difference". See
[Aggregate reports for CI](README.md#aggregate-reports-for-ci).

That mode is stricter than this command. There a single probe with one of these problems gives exit 2
for the whole run:

- a failed call, or a response id that is repeated or invalid;
- a usage block without the needed counts;
- a recompute call that reused cached tokens;
- finish reasons or token counts that do not fit together.

Here such a probe is only not valid. If at least 80% of the probes are valid, a difference in one of
them still gives exit 1. Without a difference the run gives exit 0, except after a failed call, which
gives exit 2. The JSON lists `request_failed`, `telemetry_unknown` and `recompute_cache_reuse` in
`issues`, also with exit 0 or 1. `--share-only` also checks things that this command does not check:
how far a hit reached into the prompt, whether the count of answer tokens repeats, and the slots of a
llama.cpp server.

Every report gives three counts: in how many probes the misses agreed with each other, in how many
the hits did, and in how many valid probes a hit differed from a miss. With exit 2 the terminal, the
JSON (`reason`, `next_step`) and the Markdown say why. Every divergence comes with a `Note:` that it can
be chance and that you should run it again. A second `Note:` follows if some misses or hits disagreed.

If only the hits varied, or only the misses, the report says so. That can be a sign of the cache,
because a model that varies by itself usually varies on both sides. It can also be chance. This command gives no
verdict on it. Run it again with more probes and `--repeats 5`, and keep the calls with `--save`.

`--dry-run` exits 0, and a command without `--yes` exits 2. Neither is a verdict.

Common reasons for `inconclusive`:

| Line | What to do |
|---|---|
| `recompute path did not repeat`, `cache path did not repeat` | The model gives different answers to the same request. Turn thinking off if your model allows it. See the next table. If only one of the two lines appears, read the paragraph above first. |
| `cache hit not confirmed: the provider reported 0 cached tokens` | The prompt is too short, or the cache was not ready. Raise `--prompt-tokens` or `--pause`. |
| `... the usage block has no count of cached tokens` | The service does not report reuse. There can be no verdict. |
| `recompute path reused N cached tokens` | A miss was not a miss. |
| `the first answer is empty` | The model used the whole limit for thinking. Raise `--max-tokens`. |
| `This run had no way to prove a second miss`, `this provider has no miss that the usage numbers can prove` | See "Which providers". |
| `a saved request holds no prompt` | Offline only. Save the request with its `messages` or `input`. |
| `reported model or server fingerprint changed during run` | The calls went to different versions. Try again later. |

How to turn thinking off, by the providers' pages [21]. Every row was checked against its page on
2026-12-22. None of this has been tried with a real model:

| `--provider` | Add | Takes it | Refuses it |
|---|---|---|---|
| `anthropic` | `--extra-body '{"thinking": {"type": "disabled"}}'` | Haiku 5.5 and Opus 5 (at effort high or lower), Sonnet 5. Also Opus 4.8, 4.7, 4.6 and 4.5, Sonnet 4.6 and Haiku 4.5, which do not think unless asked | Fable and Mythos 5 to 5.2, Mythos Preview, Opus 5.5 and 5.6, Sonnet 5.5 and 5.6 (error 400) |
| `anthropic` | `--extra-body '{"thinking": {"type": "between_tools"}}'` | Sonnet 5.5 (at effort high or lower) | All others |
| `anthropic` | `--anthropic-version 2023-06-01 --temperature 0` | Opus 4.6, Sonnet 4.6, Opus 4.5, Haiku 4.5 | Claude 4.7 and later, Mythos Preview |
| `bedrock` | `--extra-body '{"additionalModelRequestFields": {"thinking": {"type": "disabled"}}}'` | Haiku 5.5 and Opus 5 (at effort high or lower), Sonnet 5, Opus 4.8, 4.7 and 4.6, Sonnet 4.6. The page does not list Opus 4.5 and Haiku 4.5 | Fable and Mythos 5 to 5.2, Opus 5.5 and 5.6, Sonnet 5.5 and 5.6 |
| `openai-chat` | `--extra-body '{"reasoning_effort": "none"}'` | GPT-5.6 Sol, Terra and Luna, GPT-6 Sol and Luna, GPT-6.1 Terra. With `--miss-by key` also GPT-5.5, 5.4, 5.2 and 5.1 | GPT-6 Astra, GPT-6.1 Sol, GPT-6.2 Astra and Sol. For GPT-6.3 Astra the page does not list `none` |
| `openai-responses` | `--extra-body '{"reasoning": {"effort": "none"}}'` | As `openai-chat` | As `openai-chat` |
| `azure` | `--extra-body '{"reasoning_effort": "none"}'` | GPT-5.6, GPT-6 Sol and Luna, GPT-6.1 Terra. With `--miss-by key` also GPT-5.5, 5.4, 5.2 and 5.1 | GPT-6 Astra, GPT-6.1 Sol, GPT-6.2 Astra and Sol, GPT-6.3 Astra |
| `deepseek` | Nothing. The command already sends `thinking: {"type": "disabled"}` | | |
| `gemini` | Not possible with this command | | |

With `--temperature 0` and the default `--anthropic-version`, Anthropic refuses the call. If your
model refuses all of these, it may never repeat its own answer. Then there is no verdict.

A line `Note:` in the summary and in the Markdown says what limits the result. One of them counts
the probes whose answers were cut at `--max-tokens`. Only the text up to the cut was compared
there, and the exit code does not change. Raise `--max-tokens` to compare more.

Many current models take no temperature, so two misses can differ. If that happens in too many
probes, this command cannot separate the cache from ordinary variation. The report still counts how
often two misses, two hits, and a miss and a hit gave different answers. These counts are
observations, not a test.

## Chance

A model that varies by itself can give one answer on every miss and another on every hit of a probe,
with no link to the cache. How often that leads to exit 1 was measured with a stand-in that answers
yes or no. With the probability in the column "Rate" the answer is no. The cache plays no part, so
every exit 1 is a false alarm. Two possible answers are the hardest case: longer answers that vary
seldom agree by chance. "Old" is the order of an earlier draft of this command, where a difference
came before the 80% rule. "New" is the exit code of this version. "Exact" is the share of exit 1 from
a formula, under the new order.

This command makes all tables again. It needs no key and opens no connection:

```sh
python3 examples/hosted/chance.py --seed 2026 --runs 1000
```

It ran on 2026-12-22 on Python 3.9.6 and on 3.12.13, with the same output. Each run took 12 to 15
minutes. Each line is 1,000 runs of the whole command, so a share of 5% is known to about 1.4 points
either way.

First, every prompt varies at the same rate:

| Rate | --n | --repeats | old exit 0 | old exit 1 | old exit 2 | new exit 0 | new exit 1 | new exit 2 | exact exit 1 |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 5 | 2 | 0.0% | 49.7% | 50.3% | 0.0% | 1.4% | 98.6% | 1.47% |
| 0.2 | 5 | 2 | 8.8% | 21.6% | 69.6% | 8.8% | 5.0% | 86.2% | 5.54% |
| 0.1 | 5 | 2 | 41.1% | 8.6% | 50.3% | 41.1% | 4.8% | 54.1% | 4.69% |
| 0.02 | 5 | 2 | 94.1% | 0.3% | 5.6% | 94.1% | 0.3% | 5.6% | 0.37% |
| 0.5 | 5 | 3 | 0.0% | 15.5% | 84.5% | 0.0% | 0.0% | 100.0% | 0.01% |
| 0.2 | 5 | 3 | 1.9% | 3.6% | 94.5% | 1.9% | 0.3% | 97.8% | 0.25% |
| 0.1 | 5 | 3 | 20.0% | 1.0% | 79.0% | 20.0% | 0.3% | 79.7% | 0.26% |
| 0.02 | 5 | 3 | 86.7% | 0.0% | 13.3% | 86.7% | 0.0% | 13.3% | 0.01% |
| 0.5 | 5 | 5 | 0.0% | 1.8% | 98.2% | 0.0% | 0.0% | 100.0% | 0.00% |
| 0.2 | 5 | 5 | 0.0% | 0.1% | 99.9% | 0.0% | 0.0% | 100.0% | 0.00% |
| 0.1 | 5 | 5 | 5.2% | 0.0% | 94.8% | 5.2% | 0.0% | 94.8% | 0.00% |
| 0.02 | 5 | 5 | 76.8% | 0.0% | 23.2% | 76.8% | 0.0% | 23.2% | 0.00% |
| 0.5 | 10 | 2 | 0.0% | 74.9% | 25.1% | 0.0% | 0.0% | 100.0% | 0.04% |
| 0.2 | 10 | 2 | 2.0% | 37.7% | 60.3% | 2.0% | 1.7% | 96.3% | 2.02% |
| 0.1 | 10 | 2 | 26.4% | 14.4% | 59.2% | 26.4% | 6.0% | 67.6% | 5.80% |
| 0.02 | 10 | 2 | 95.7% | 0.3% | 4.0% | 95.7% | 0.3% | 4.0% | 0.75% |
| 0.5 | 10 | 3 | 0.0% | 26.1% | 73.9% | 0.0% | 0.0% | 100.0% | 0.00% |
| 0.2 | 10 | 3 | 0.0% | 7.9% | 92.1% | 0.0% | 0.0% | 100.0% | 0.02% |
| 0.1 | 10 | 3 | 8.6% | 1.5% | 89.9% | 8.6% | 0.1% | 91.3% | 0.18% |
| 0.02 | 10 | 3 | 89.8% | 0.0% | 10.2% | 89.8% | 0.0% | 10.2% | 0.01% |
| 0.5 | 10 | 5 | 0.0% | 1.9% | 98.1% | 0.0% | 0.0% | 100.0% | 0.00% |
| 0.2 | 10 | 5 | 0.0% | 0.7% | 99.3% | 0.0% | 0.0% | 100.0% | 0.00% |
| 0.1 | 10 | 5 | 0.7% | 0.1% | 99.2% | 0.7% | 0.0% | 99.3% | 0.00% |
| 0.02 | 10 | 5 | 74.2% | 0.0% | 25.8% | 74.2% | 0.0% | 25.8% | 0.00% |

What the table says:

- The 80% rule removes most false alarms if every prompt varies. At the defaults (`--n 5
  --repeats 2`) about 5 of 100 runs are left at a rate of 0.1 or 0.2.
- A model that changes one answer in ten gives exit 2 in about half of the runs at the defaults, and
  in more of them with a higher `--n` or `--repeats`. The others are mostly exit 0. So exit 0 does not
  show that a model repeats itself.

That is not the worst case. In a real set some prompts have a steady answer and a few do not. The
steady ones keep the run above 80%, and each of the others can differ by chance:

| Prompts that vary | Rate | --n | --repeats | exit 0 | exit 1 | exit 2 | exact exit 1 |
|---|---|---|---|---|---|---|---|
| 1 of 5 | 0.5 | 5 | 2 | 87.2% | 12.8% | 0.0% | 12.50% |
| 1 of 5 | 0.2 | 5 | 2 | 95.5% | 4.5% | 0.0% | 5.12% |
| 2 of 5 | 0.5 | 5 | 2 | 21.1% | 22.0% | 56.9% | 23.44% |
| 2 of 5 | 0.2 | 5 | 2 | 60.0% | 10.7% | 29.3% | 9.98% |
| 3 of 5 | 0.5 | 5 | 2 | 3.6% | 13.1% | 83.3% | 11.91% |
| 3 of 5 | 0.2 | 5 | 2 | 35.7% | 10.2% | 54.1% | 10.15% |
| 1 of 5 | 0.5 | 5 | 3 | 96.5% | 3.5% | 0.0% | 3.12% |
| 1 of 5 | 0.2 | 5 | 3 | 98.7% | 1.3% | 0.0% | 0.82% |
| 2 of 5 | 0.5 | 5 | 3 | 6.8% | 6.7% | 86.5% | 6.15% |
| 2 of 5 | 0.2 | 5 | 3 | 46.0% | 2.0% | 52.0% | 1.63% |
| 3 of 5 | 0.5 | 5 | 3 | 0.4% | 1.1% | 98.5% | 0.85% |
| 3 of 5 | 0.2 | 5 | 3 | 17.6% | 1.6% | 80.8% | 1.13% |
| 1 of 5 | 0.5 | 5 | 5 | 99.6% | 0.4% | 0.0% | 0.20% |
| 1 of 5 | 0.2 | 5 | 5 | 100.0% | 0.0% | 0.0% | 0.02% |
| 2 of 5 | 0.5 | 5 | 5 | 0.6% | 0.0% | 99.4% | 0.39% |
| 2 of 5 | 0.2 | 5 | 5 | 19.7% | 0.0% | 80.3% | 0.04% |
| 3 of 5 | 0.5 | 5 | 5 | 0.0% | 0.1% | 99.9% | 0.00% |
| 3 of 5 | 0.2 | 5 | 5 | 3.0% | 0.0% | 97.0% | 0.01% |
| 1 of 10 | 0.5 | 10 | 2 | 89.2% | 10.8% | 0.0% | 12.50% |
| 1 of 10 | 0.2 | 10 | 2 | 93.9% | 6.1% | 0.0% | 5.12% |
| 2 of 10 | 0.5 | 10 | 2 | 75.9% | 24.1% | 0.0% | 23.44% |
| 2 of 10 | 0.2 | 10 | 2 | 90.3% | 9.7% | 0.0% | 9.98% |
| 3 of 10 | 0.5 | 10 | 2 | 22.8% | 34.9% | 42.3% | 33.01% |
| 3 of 10 | 0.2 | 10 | 2 | 72.3% | 14.0% | 13.7% | 14.59% |
| 1 of 10 | 0.5 | 10 | 3 | 97.9% | 2.1% | 0.0% | 3.12% |
| 1 of 10 | 0.2 | 10 | 3 | 99.3% | 0.7% | 0.0% | 0.82% |
| 2 of 10 | 0.5 | 10 | 3 | 93.7% | 6.3% | 0.0% | 6.15% |
| 2 of 10 | 0.2 | 10 | 3 | 98.3% | 1.7% | 0.0% | 1.63% |
| 3 of 10 | 0.5 | 10 | 3 | 8.9% | 9.4% | 81.7% | 9.09% |
| 3 of 10 | 0.2 | 10 | 3 | 58.4% | 2.8% | 38.8% | 2.44% |
| 1 of 10 | 0.5 | 10 | 5 | 99.8% | 0.2% | 0.0% | 0.20% |
| 1 of 10 | 0.2 | 10 | 5 | 99.9% | 0.1% | 0.0% | 0.02% |
| 2 of 10 | 0.5 | 10 | 5 | 99.7% | 0.3% | 0.0% | 0.39% |
| 2 of 10 | 0.2 | 10 | 5 | 100.0% | 0.0% | 0.0% | 0.04% |
| 3 of 10 | 0.5 | 10 | 5 | 0.3% | 0.7% | 99.0% | 0.58% |
| 3 of 10 | 0.2 | 10 | 5 | 30.0% | 0.0% | 70.0% | 0.06% |

What this table says:

- `--repeats` is what helps. One prompt whose answer is yes or no at random differs by chance in 12.5%
  of runs with `--repeats 2`, in 3.12% with 3 and in 0.20% with 5.
- More probes do not help. Each prompt that varies is one more chance to differ.

The largest exact share of exit 1, over every number of prompts that vary and every rate from 0.01 to
0.5 in steps of 0.01:

| --n | --repeats | largest exit 1 | prompts that vary | rate |
|---|---|---|---|---|
| 5 | 2 | 23.44% | 2 | 0.5 |
| 5 | 3 | 6.15% | 2 | 0.5 |
| 5 | 4 | 1.56% | 2 | 0.5 |
| 5 | 5 | 0.39% | 2 | 0.5 |
| 10 | 2 | 33.01% | 3 | 0.5 |
| 10 | 3 | 9.09% | 3 | 0.5 |
| 10 | 4 | 2.33% | 3 | 0.5 |
| 10 | 5 | 0.58% | 3 | 0.5 |

A search with a rate of its own for each prompt found no larger share. With more than 10 probes the
largest share is higher. A safe bound for `--repeats 5` is 0.2% for each prompt whose answer can vary.

The other side: here every hit truly differs from every miss, in a share of the probes. The rate is
chance on top of it. Each cell is the share of runs with exit 1 (found), then with exit 0 (missed).
The rest is exit 2.

| Probes that differ | --n | --repeats | rate 0.0 | rate 0.02 | rate 0.1 |
|---|---|---|---|---|---|
| 100% | 5 | 2 | 100.0% / 0.0% | 94.9% / 0.0% | 46.6% / 0.0% |
| 50% | 5 | 2 | 97.5% / 2.5% | 89.3% / 5.1% | 45.9% / 2.9% |
| 10% | 5 | 2 | 42.2% / 57.8% | 37.0% / 57.2% | 19.4% / 26.9% |
| 100% | 5 | 3 | 100.0% / 0.0% | 88.7% / 0.0% | 23.0% / 0.0% |
| 50% | 5 | 3 | 96.6% / 3.4% | 85.3% / 3.6% | 19.8% / 0.9% |
| 10% | 5 | 3 | 40.2% / 59.8% | 34.4% / 54.5% | 7.9% / 16.3% |
| 100% | 5 | 5 | 100.0% / 0.0% | 78.8% / 0.0% | 5.3% / 0.0% |
| 50% | 5 | 5 | 95.9% / 4.1% | 74.9% / 2.7% | 4.3% / 0.1% |
| 10% | 5 | 5 | 43.5% / 56.5% | 28.7% / 49.9% | 1.4% / 3.5% |
| 100% | 10 | 2 | 100.0% / 0.0% | 95.4% / 0.0% | 30.0% / 0.0% |
| 50% | 10 | 2 | 99.8% / 0.2% | 97.2% / 0.2% | 31.2% / 0.0% |
| 10% | 10 | 2 | 64.0% / 36.0% | 59.1% / 36.3% | 20.2% / 11.0% |
| 100% | 10 | 3 | 100.0% / 0.0% | 90.1% / 0.0% | 8.1% / 0.0% |
| 50% | 10 | 3 | 100.0% / 0.0% | 90.5% / 0.3% | 8.7% / 0.1% |
| 10% | 10 | 3 | 65.2% / 34.8% | 56.6% / 34.3% | 4.2% / 3.8% |
| 100% | 10 | 5 | 100.0% / 0.0% | 71.8% / 0.0% | 0.6% / 0.0% |
| 50% | 10 | 5 | 100.0% / 0.0% | 72.9% / 0.1% | 0.9% / 0.0% |
| 10% | 10 | 5 | 63.7% / 36.3% | 47.0% / 25.4% | 0.1% / 0.0% |

So a model that repeats itself and differs in half of the probes is found nearly always. A
difference in one probe of ten is missed in about a third of the runs with `--n 10`, and in more than
half with `--n 5`. Exit 0 says only that these probes showed nothing.

The price of `--repeats 5` is more exit 2. If a model changes one answer in fifty on every prompt, 25.8%
of the runs with `--n 10 --repeats 5` end without a verdict, against 10.2% with `--repeats 3`. A true
difference in every probe is then found in 71.8% of runs, against 90.1%. If it changes one answer in ten,
nearly every run ends with exit 2.

The numbers hold for calls that vary independently of each other. A model whose answers change over
time, or by machine, can do worse. No real model was measured.

## Spend control

- Without `--yes` nothing is sent.
- `--max-calls` and `--max-output-tokens` are hard limits for the whole run, retries included. A
  plan that does not fit them is refused before the first call.
- A lost connection or a server error counts as a full answer against the output limit, because
  the provider may have generated and billed it.
- The input limit in the plan counts one token for each byte. The real number is lower.
- A rate limit, an overload, a server error or a lost connection is tried again at most
  `--retries` times, after the wait that the provider asks for. If that is longer than
  `--max-wait`, the run stops.
- Any other refusal, such as a bad key, stops the run at once. So does a spend limit.
- `--pause` is the least time between two calls.
- `--repeats` raises the number of calls. The plan, the limits and the refusal of a plan that does not
  fit count them.
- The fields of `--extra-body` in the table below are refused, because the limits in the plan would no
  longer hold. They are the ones we found on the listed pages. All other fields are sent as they are,
  and one of them could still raise the output. The plan names them and says that what they do is
  outside its bounds.

| `--provider` | Refused in `--extra-body` | Page |
|---|---|---|
| every one | `max_tokens`, `max_completion_tokens`, `max_output_tokens`, `n`, and every field that this command sets itself | [8], [9], [10], [13], [22] |
| `anthropic` | `tools`: with server tools the output can exceed `max_tokens` | [8] |
| `openai-chat`, `openai-responses`, `azure`, `deepseek`, `compatible` | `best_of`. It is documented for the older OpenAI Completions API. The chat pages do not list it | [23] |
| `bedrock` | `inferenceConfig`, which holds `maxTokens`. In `additionalModelRequestFields`, at any depth: `max_tokens`, `max_completion_tokens`, `maxTokens`, `max_gen_len`, `maxTokenCount`, `num_generations`, `n` | [12], [24] |
| `gemini` | `generation_config`, which holds `max_output_tokens`. Also `agent` and `agent_config`, which has a token limit of its own | [14] |

A run that was stopped still writes its report. It exits 2, unless at least 80% of the planned probes
were valid by then and one of them differed.

## Your key and your text

- The key is read from an environment variable. `--key-env` changes its name. There is no option
  that takes the key itself.
- The key goes only into the request header. If a server sends it back, it is replaced by
  `[key removed]`. This also holds for the Markdown and for files of `--save`. With
  `--from-responses` the command can remove a key only if its variable is set, because it does not
  know the key otherwise. There a value of fewer than 12 characters is ignored, because it is no key.
  The names of the fields of a report are never changed.
- Plain `http` is refused, except to this computer. Redirects are not followed.
- The reports hold no prompt. The JSON report holds up to 40 characters of each answer that
  differs. A short answer can be there in full. The Markdown holds only the position. `--no-text`
  leaves the text out, and the provider's error messages too.
- `--extra-body` is in the JSON report as you gave it, so put no account or user id in it.
- Response ids, item ids and your own `--base-url` are left out. Ids in error messages and in model
  names, such as the account number in an ARN, are removed by their usual form. `--keep-ids` keeps
  all of these.
- `--save FOLDER` keeps every request and response with the full text. Keep it private if your
  prompts are.

## Check saved calls, without a key

```sh
llm-cachecheck-hosted --provider anthropic --from-responses FOLDER
```

This sends nothing. It uses the same rules on calls that `--save` or your own code saved. For
`compatible`, give the same `--isolation-field`. Each probe has a folder, and each call has two
files with the JSON exactly as it was sent and received:

```
FOLDER/first-question/miss-1.request.json     miss-1.response.json
                      hit-1.request.json      hit-1.response.json
                      miss-2.request.json     miss-2.response.json
                      hit-2.request.json      hit-2.response.json
```

With `--repeats 3` there are also `miss-3` and `hit-3`, and so on up to 5. Without the run file of
`--save` the highest number in the folder is taken as K, so a missing call makes its probe not valid.
`--repeats` sets K yourself.

Offline mode follows the same provider rule as a live run. `gemini`, `compatible` without
`--isolation-field` and `bedrock` with a model that is not Claude give observations and exit 2, also
when the folder holds two calls that read 0 tokens. The numbers of tokens read are printed.

A saved request must hold its prompt, in `messages` or in `input` for OpenAI Responses. A request
without one makes the probe not valid, because nothing then shows that the calls had the same prompt.
For `compatible` each miss and hit must also hold the isolation field.

For `bedrock` the address names the model, not the body. So the request file also needs
`"modelId": "MODEL"`, the name that the AWS SDK uses. `--save` and the example script write it. If
it is absent, give `--model`. Without either there is no verdict. `--profile-model` works here as in a
live run.

`--save` also writes `cachecheck-run.json`. It holds the planned number of probes, the number of repeats, why the run
stopped and which probes failed. With it a stopped or failed run gives the same outcome offline. A
folder that you made yourself has no such file. Then the probe folders are counted, and the report
says that the planned number is unknown.

`opening` and `write-1` can be there too. The names say what you wanted. The usage numbers in the
responses decide what is counted. All requests must be equal apart from the cache fields.

[examples/hosted/](examples/hosted/README.md) has one small script per provider that saves such
calls. An official SDK works as well.

For `gemini` this mode also reads replies of the older `generateContent` method.

## In CI

The exit code is the gate, and `--out` is the machine-readable result.

| Exit | What it means for a pipeline |
|---|---|
| 1 | A finding. Look at it before you ship. Run the probes that differed again with `--repeats 5`. If they differ again, chance is unlikely. If they do not, that is no proof of chance, because a real difference can also be rare |
| 2 | No finding and no pass. The model varied, a call failed, the numbers proved nothing, the key was missing, the plan was over a limit, or the command had an error. Show it, and do not count it as a success. There may be no report file |
| 0 | No difference in these probes, with at least 80% of them valid |

The recommended gate is `--n 10 --repeats 5`, with exit 1 as the only failure. For a model that varies
only by chance the largest false-alarm share is 0.58% of runs, or about 1 in 170 (see
[Chance](#chance)). With `--n 10 --repeats 3` it is 9.09%, about 1 in 11. With the defaults it is
23.44%, about 1 in 4. Do not gate on those. The gate needs prompts whose answers are steady. A model
that varies on many of them gives exit 2.

The step below fails on exit 1 and shows a warning on exit 2. Your file needs at least 10
conversations. Both shell parts were run with `bash -e` against a stand-in for the exits 0, 1 and 2, and
without a key. The job itself was not run. A missing secret, as in a pull request from a fork, gives
exit 2 and so only the warning:

```yaml
- run: python3 -m pip install ./cachecheck
- run: |
    code=0
    llm-cachecheck-hosted --provider anthropic --model MODEL --probes my_probes.jsonl \
      --n 10 --repeats 5 --max-calls 130 --no-text --out cachecheck.json --yes || code=$?
    if [ "$code" -eq 2 ]; then echo "::warning::CacheCheck gave no verdict. This is not a pass."; fi
    test "$code" -eq 0 || test "$code" -eq 2
  env:
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
- if: always()
  run: if [ -f cachecheck.md ]; then cat cachecheck.md >> "$GITHUB_STEP_SUMMARY"; fi
```

This plan has 120 calls, and at most 130 are sent, with at most 133,120 output tokens. To fail on exit 2 as
well, leave out everything after `--yes` and the two lines below it.

## For a paper or a report

- `--save calls` keeps the requests and responses. Anyone can check them with
  `--from-responses calls` and without a key. They are as sent and received, apart from the ids and
  the key, which are removed, and `modelId`, which is added for Bedrock.
- The JSON report has `schema` and `schema_version`, the settings, K (`repeats`), the SHA-256 of your
  probe file and, for each call, the usage numbers, the finish reason, the time, and the SHA-256 of the
  request without its cache fields and of the answer. A reader can check a verdict from these alone:
  the answers of a valid probe have one hash on all misses and one on all hits.
- `summary` has the agreement counts: `misses_agreed` of `misses_compared`, `hits_agreed` of
  `hits_compared`, `probes_diverged` of `probes_valid`, and `probes_needed`.
- Report `--n`, `--repeats` and these counts next to the outcome. The tables in [Chance](#chance) can
  be made again with one command.
- The report ends with the paper to cite for the method.
- State the model, the date and the provider. A hosted model can change at any time.

## What it cannot conclude

- Exit 1 does not rule out chance. A higher `--repeats` makes a chance finding rarer. With
  `--repeats 5` it is rare for a model whose calls vary independently.
- No difference on these probes does not mean that no request can differ.
- It says nothing about which answer is better.
- The usage numbers are the provider's word. OpenAI describes `cached_tokens` as billed cache
  reads, and says that a read at the cached price does not prove that stored state was reused. The
  Azure page does not say. The summary and the Markdown repeat this in a `Note:` line.
- A hit and a miss can also run on different machines. A difference shows that the two kinds of
  calls disagree. It does not prove that the cache is the only cause.
- Not covered: streaming, tools, images, Gemini's explicit caches, Vertex AI, and AWS signed
  requests.

## Where the facts come from

Every page was read on 2026-12-21, except [21] to [24], read on 2026-12-22. Pages [2], [3], [4],
[6], [8], [9], [10], [12], [13], [14], [16] and [18] were read again that day, [8] to [14] only for
the fields that limit the output. A field or limit that is not listed here is not used.

### Caching

| Provider | Request field | Shortest prompt | Lifetime |
|---|---|---|---|
| Anthropic [1] | `cache_control: {"type": "ephemeral"}` | 512, 1,024, 2,048 or 4,096 tokens, by model | 5 minutes, renewed by use, or 1 hour |
| OpenAI [2] | GPT-5.6 and later: `prompt_cache_options`. Earlier: automatic | 1,024 tokens for GPT-5.6 and later | GPT-5.6 and later: 30 minutes by default. Earlier: 5 to 10 minutes without use in memory, or up to 24 hours |
| Azure OpenAI [3] | As OpenAI | 1,024 tokens | GPT-5.6 and later: at least 30 minutes. Earlier: as OpenAI |
| Amazon Bedrock [4] | Claude: `cachePoint`. Nova: automatic, and `cachePoint`. OpenAI models: automatic only in Converse | 512 to 4,096 tokens, by model | Claude: 5 minutes, or 1 hour for some models. Nova: 5 minutes. OpenAI models and Ergo: 30 minutes |
| DeepSeek [5] | Automatic, kept apart by `user_id` | Not stated | Hours to days |
| Google Gemini [6] | Automatic. From 2027-01-12, Gemini 4 can turn writes off with `cache_control` | 4,096 tokens for Gemini 4 | Up to 24 hours, not guaranteed. From 2027-01-12 at least 5 minutes by default for Gemini 4 |
| Fireworks [7] | Automatic, kept apart by `prompt_cache_isolation_key` | Not verified | At least several minutes |

The built-in probes have more words than 1,024, or than 4,096 for Anthropic, Bedrock and Gemini.
If your model has a lower minimum, `--prompt-tokens` makes them shorter.

### Requests and usage numbers

| Provider | Address and key header | Tokens read | Tokens written |
|---|---|---|---|
| Anthropic [1][8] | `POST /v1/messages`, `x-api-key`, `anthropic-version` | `cache_read_input_tokens` | `cache_creation_input_tokens` |
| OpenAI Chat [2][9] | `POST /v1/chat/completions`, `Authorization: Bearer` | `prompt_tokens_details.cached_tokens` | `prompt_tokens_details.cache_write_tokens` |
| OpenAI Responses [2][10] | `POST /v1/responses`, `Authorization: Bearer` | `input_tokens_details.cached_tokens` | `input_tokens_details.cache_write_tokens` |
| Azure OpenAI [3][11] | `POST /openai/v1/chat/completions`, `api-key` | As OpenAI Chat | As OpenAI Chat |
| Amazon Bedrock [4][12] | `POST /model/MODEL/converse`, `Authorization: Bearer` | `cacheReadInputTokens` (can be absent, and leaves out Nova's automatic reuse) | `cacheWriteInputTokens` (can be absent) |
| DeepSeek [5][13] | `POST /chat/completions`, `Authorization: Bearer` | `prompt_cache_hit_tokens` and `prompt_tokens_details.cached_tokens` | None |
| Google Gemini [6][14] | `POST /v1beta/interactions`, `x-goog-api-key` | `total_cached_tokens` | None |
| Fireworks [7] | `POST /inference/v1/chat/completions`, `Authorization: Bearer` | `prompt_tokens_details.cached_tokens` | None |

For Anthropic the default of `--anthropic-version` is `2026-10-21`. That version takes no
temperature. An older model may take one with `--anthropic-version 2023-06-01`.

### Errors

| Provider | Bad key | Rate limit | Overloaded | Hint to wait |
|---|---|---|---|---|
| Anthropic [15] | 401 `authentication_error` | 429 `rate_limit_error` | 529 `overloaded_error` | `retry-after`, `x-should-retry` |
| OpenAI [16] | 401 | 429 | 503 `server_is_overloaded` | `retry-after-ms`, `retry-after`, `x-should-retry` |
| Azure OpenAI [17] | Not verified | 429 | Not verified | `retry-after-ms` |
| Amazon Bedrock [18] | Not verified. 403 `AccessDeniedException` is documented for missing permission | 429 `ThrottlingException` | 503 `ServiceUnavailableException` [12], 529 `overloaded_error` | `Retry-After`, not always sent |
| DeepSeek [19] | 401 | 429 | 503 | Not stated |
| Google Gemini [20] | 401 `authentication` | 429 `rate_limit_exceeded`, `too_many_requests` | 503 `service_unavailable` | Not stated |

The shape of the error body is not verified for Bedrock and DeepSeek. The command then prints the
status and any `message` it finds. Without a hint it waits 1, 2, 4 and more seconds.

### Pages

1. https://platform.claude.com/docs/en/build-with-claude/prompt-caching
2. https://developers.openai.com/api/docs/guides/prompt-caching
3. https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/prompt-caching
4. https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
5. https://api-docs.deepseek.com/guides/kv_cache and
   https://api-docs.deepseek.com/quick_start/rate_limit/
6. https://ai.google.dev/gemini-api/docs/caching and
   https://aistudio.google.com/docs/caching.md
7. https://docs.fireworks.ai/guides/prompt-caching.md and
   https://docs.fireworks.ai/api-reference/post-chatcompletions.md
8. https://platform.claude.com/docs/en/api/messages/create and
   https://platform.claude.com/docs/en/api/versioning
9. https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create.md
10. https://developers.openai.com/api/reference/resources/responses/methods/create.md
11. https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle
12. https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html and
    https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_TokenUsage.html and
    https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys-use.html
13. https://api-docs.deepseek.com/api/create-chat-completion/
14. https://aistudio.google.com/api-reference/interactions-api.md
15. https://platform.claude.com/docs/en/api/errors
16. https://developers.openai.com/api/docs/guides/error-codes.md and
    https://developers.openai.com/api/docs/guides/rate-limits.md
17. https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/quota
18. https://docs.aws.amazon.com/bedrock/latest/userguide/troubleshooting-api-error-codes.html
19. https://api-docs.deepseek.com/quick_start/error_codes/
20. https://aistudio.google.com/docs/api-errors.md
21. https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration and
    https://docs.aws.amazon.com/bedrock/latest/userguide/claude-messages-adaptive-thinking.html and
    https://developers.openai.com/api/docs/guides/reasoning.md and
    https://developers.openai.com/api/docs/models/gpt-5.6-sol.md (also gpt-5.6-terra, gpt-5.6-luna,
    gpt-6-sol, gpt-6-luna, gpt-6-astra, gpt-6.1-sol, gpt-6.1-terra, gpt-6.2-astra, gpt-6.2-sol,
    gpt-6.3-astra, gpt-5.5, gpt-5.4, gpt-5.2 and gpt-5.1) and
    https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/reasoning and
    https://api-docs.deepseek.com/guides/thinking_mode
22. https://docs.fireworks.ai/api-reference/post-chatcompletions.md and
    https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/azureopenai/chat
23. https://developers.openai.com/api/reference/resources/completions/methods/create.md
24. https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters.html and its pages for
    Anthropic Claude Messages, Cohere Command and Command R, Meta Llama, Mistral AI, AI21 Jamba,
    Writer Palmyra X4 and X5, DeepSeek,
    Amazon Titan Text and OpenAI, and
    https://docs.aws.amazon.com/nova/latest/userguide/complete-request-schema.html and
    https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InferenceConfiguration.html

The other compatible services: https://openrouter.ai/docs/guides/best-practices/prompt-caching.md,
https://console.groq.com/docs/prompt-caching.md,
https://docs.together.ai/docs/inference/chat/prompt-caching.md,
https://docs.grok.com/developers/advanced-api-usage/prompt-caching/usage-and-pricing.md and
https://docs.mistral.ai/inference/conversations/advanced/prompt-caching.

## All options

`llm-cachecheck-hosted --help` explains each one: `--provider`, `--model`, `--from-responses`,
`--dry-run`, `--yes`, `--key-env`, `--base-url`, `--region`, `--anthropic-version`, `--miss-by`,
`--isolation-field`, `--profile-model`, `--probes`, `--n`, `--repeats`, `--prompt-tokens`, `--max-tokens`, `--temperature`,
`--extra-body`, `--max-calls`, `--max-output-tokens`, `--pause`, `--retries`, `--max-wait`,
`--timeout`, `--save`, `--no-text`, `--keep-ids`, `--out`, `--markdown`, `--version`.
