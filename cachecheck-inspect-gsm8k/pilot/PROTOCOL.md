# Does the Inspect cache flag change an evaluation score?

**Independent pilot protocol, revision 1.** No independent results or public registration accompany this kit. The study operator must keep the dated local test history separate from the GPU run. This is a bounded diagnostic exercise on 100 fixed questions. Before running it, record a dated, read-only copy or commit of the plan, the untouched template and the exact environment. A private timestamped plan documents prior intent. Describe it as a public preregistration only if it is actually registered before outcomes are observed.

## Question and decision

The [Inspect issue](https://github.com/UKGovernmentBEIS/inspect_ai/issues/6483) shows that a requested cache-off flag can disappear. A [prior live check](https://github.com/UKGovernmentBEIS/inspect_ai/issues/6483#issuecomment-6803096651) saw cached tokens. The [maintainer's December 8 response](https://github.com/UKGovernmentBEIS/inspect_ai/issues/6483#issuecomment-7533794237) asks whether this affected a real evaluation. Use a normal Inspect task with its own scorer. Do not substitute a synthetic cache probe for a task score.

**Primary measure.** Count questions whose scored correctness differs between A and B in the same direction twice, with identical answer text, stop reason and score within each arm, measured hits on both A runs, and zero reuse on both B runs. Report both directions out of all 100. A passes `enable_prefix_caching=false` to Inspect. B is the maintainer's explicit workaround that also requests off. There is no assumed beneficial direction.

**Secondary measures.** Report each run's accuracy, A minus B percentage points for each pair, total text changes, all score disagreements including unstable items, within-arm instability and truncation. Check every primary discordance against the actual numeric answer and explain formatting failures. Do not regrade the primary endpoint. A score change on one item can cancel another. A task-level change requires a nonzero aggregate difference. Describe this as a pilot on a fixed subset with a shared prefix and dependent observations. It cannot establish typical incidence or field adoption.

## Freeze before use

- Use [Inspect 0faeb24](https://github.com/UKGovernmentBEIS/inspect_ai/blob/0faeb24835dff5859402a97dada507f39a7d198d/src/inspect_ai/_util/local_server.py#L444-L455), the [vLLM provider](https://github.com/UKGovernmentBEIS/inspect_ai/blob/0faeb24835dff5859402a97dada507f39a7d198d/src/inspect_ai/model/_providers/vllm.py#L476-L519) and [vLLM 0.33.0](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/engine/arg_utils.py#L3075-L3081). The server default is model-dependent. Confirm observed behavior. Recheck upstream issue status before presenting historical behavior as current.
- Pin [Inspect Evals 4a585c7, GSM8K](https://github.com/UKGovernmentBEIS/inspect_evals/blob/4a585c76ec67397e99b6331ef4aad1dd2060bb74/src/inspect_evals/gsm8k/gsm8k.py#L27-L100). Use the first 100 unshuffled [main test rows](https://huggingface.co/datasets/openai/gsm8k/tree/cc7b047b6e5bb11b4f1af84efc572db110a51b3c/main) in dataset order, 10 training examples with seed 42, and the task's built-in numeric match scorer. The test Parquet SHA-256 is `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59`. The paired CSV contains hashes of the original UTF-8 question strings, with no whitespace edits or added newline. Save an untouched copy.
- Use [Qwen2.5-3B-Instruct revision aa8e725](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1), BF16 on one dedicated supported NVIDIA GPU. Freeze Python, package lock, driver, CUDA, device, model/tokenizer revisions, chat template, generation settings, parallelism and engine options. Unset inherited server overrides, response caching, other traffic and external cache connectors. Keep launch logs and model outputs private. Use one request at a time.

## Run the same scored task four times

Sequence **A1 → B1 → B2 → A2**. Pair A1 with B1 and A2 with B2. Start fresh Inspect and vLLM processes each time with empty prefix state. No unrelated warm-up prompts. Verify request order against the pinned questions. Use the [pilot launcher](README.md) for measurement. The command below describes the intended task options. Running this example alone omits telemetry capture. The launcher also sets the log directory and disables the interactive display.

```sh
# Set exactly one for the run. A1 and A2 use the first line.
ARM_ARG=enable_prefix_caching=false
# ARM_ARG=no_enable_prefix_caching=true  # B1 and B2

inspect eval inspect_evals/gsm8k \
  --model vllm/Qwen/Qwen2.5-3B-Instruct --limit 100 \
  -T fewshot=10 -T fewshot_seed=42 -T shuffle_fewshot=true \
  --temperature 0 --seed 42 --max-tokens 512 \
  --max-samples 1 --max-connections 1 --max-retries 0 \
  -M host=127.0.0.1 -M dtype=bfloat16 -M generation_config=vllm \
  -M revision=aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  -M tokenizer_revision=aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  -M enable_prompt_tokens_details=true -M "$ARM_ARG" \
  -M configure_logging=true --log-level debug --log-format json
```

- A should omit the prefix flag. B should include `--no-enable-prefix-caching`. Record the effective command, actual engine cache setting and hit counts before examining results. Keep secrets and model inputs out of shared artifacts. The [CLI](https://github.com/UKGovernmentBEIS/inspect_ai/blob/0faeb24835dff5859402a97dada507f39a7d198d/src/inspect_ai/_cli/eval.py#L605-L666) controls concurrency and sample count. Inspect's response cache must remain off.
- Save each original log, its SHA-256 digest, start/end UTC times, observed flag and environment fingerprint. Verify no hidden retries, extra model calls, process reuse, sample replacement or traffic. Stop for a mismatch, missing usage, failed request, environment change or a budget cap fixed in advance. Preserve incomplete attempts. Resolve technical faults before a separately dated restart of all four runs. Never restart for a null score, low flip count or an unfavorable direction.
- Require identical prompts and token lengths across arms, explicit zero hits throughout B and at least 90/100 questions with positive cached counts in both A runs and stable within-arm answers, grade and finish reason in both conditions. This requires as many stable exposed items as the deployed 0.4.0 evaluator. The earlier draft required only repeated exposure for coverage. The stricter rule was selected before any GPU scores were observed. This is a preselected pilot quality check for a long shared prefix. The first question may be cold. Missing counts are unknown. A failure means inconclusive for cache attribution. Report the diagnostics. Do not swap models, task, limits or prompts after seeing scores.

**Check for hidden zeros.** A client may fill an absent counter with zero or omit an explicit zero when it saves the log. Compare the original per-request server usage with saved Inspect fields, including A hits and B misses. If B omits counts, first check the original responses for explicit zeros tied to the same request IDs. Use those verified values if present. If the original responses also omit counts or the origin of a zero is unclear, record the trial as inconclusive for cache exposure. Never infer zero from a flag or a dashboard average. Validate the reporting path on a separate non-study example, then freeze a corrected protocol before a new full run.

## Record and analyze

The [importer](adapter/README.md) fills these six columns in a new private CSV for each run. Keep the original template unchanged. Keep all 100 positions in the given order and retain the source logs privately. No Inspect installation is needed for the offline arithmetic.

| Column suffix | Value |
|---|---|
| prompt_sha256 | SHA-256 of UTF-8 JSON for the ordered input messages, using only role and content, sorted object keys, compact separators, no ASCII escaping or trailing newline. Exclude the answer and volatile metadata. |
| prompt_tokens | Total prompt tokens before cache subtraction, e.g. raw usage.prompt_tokens. If using Inspect, sum input_tokens, input_tokens_cache_read and any cache-write tokens. |
| cached_tokens | Per-response usage.prompt_tokens_details.cached_tokens, or Inspect's input_tokens_cache_read, including explicit zero. [Mapping](https://github.com/UKGovernmentBEIS/inspect_ai/blob/0faeb24835dff5859402a97dada507f39a7d198d/src/inspect_ai/model/_openai.py#L1177-L1204) |
| answer_sha256 | SHA-256 of exact UTF-8 final answer text before grading or normalization, with no added newline. |
| finish | Inspect's stop or max_tokens. Retain truncated cases. A model error or other finish reason requires review and stops this protocol. |
| correct | 1 for the task's C, 0 for I. [Inspect score constants](https://github.com/UKGovernmentBEIS/inspect_ai/blob/0faeb24835dff5859402a97dada507f39a7d198d/src/inspect_ai/scorer/_metric.py#L49-L53) |

The launcher verifies the full ordered prompt digest from the pinned task and raw request order, then imports the four logs and calls the published evaluator. The SHA-256 of the ordered prompt digests joined by LF is `4e65206f1761e8aedecf10672e30701b25153a22006a1df57cde388e0dbac388`. It was established from an offline end-to-end run of the pinned task with simulated replies. It covers structured messages before the server renders the chat template.

**Report regardless of result.** Record both spellings, versions, per-run scores and hits, discrepancies, any instability and paired totals. A repeatable score flip with verified exposure is a candidate concrete example for issue #6483, subject to manual audit. A null result means no verified effect in this pilot. Keep the null result and the documented workaround. If sharing later, use a redacted result and the [issue-first contribution policy](https://github.com/UKGovernmentBEIS/inspect_ai/blob/0faeb24835dff5859402a97dada507f39a7d198d/CONTRIBUTING.md#what-we-accept). An author-run comparison remains validation. Count subsequent upstream adoption only when an outside party documents a decision or change.
