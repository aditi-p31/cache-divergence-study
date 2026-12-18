# Does an Inspect cache flag change GSM8K grades?

**Three of the first 100 GSM8K questions changed grade in both comparisons.** One favored A and two favored B. Each setting produced the same text, finish reason and grade on every question when repeated.

This author-operated run on 18 December 2026 investigates [Inspect AI issue #6483](https://github.com/UKGovernmentBEIS/inspect_ai/issues/6483). Both arguments request that the vLLM provider turn prefix caching off. The provider generated different server commands.

| Argument passed to Inspect | Observed server arguments | Requests with reuse in each pass | Correct in each pass |
|---|---|---:|---:|
| A · `-M enable_prefix_caching=false` | Prefix flag omitted | 99/100 | 78/100 |
| B · `-M no_enable_prefix_caching=true` | `--no-enable-prefix-caching` present | 0/100 | 79/100 |

Each of the four passes started a fresh server in A1, B1, B2, A2 order. The first request of each A pass reported zero cached tokens. Each of the next 99 reported 2,096. B reported explicit zeros throughout. All 400 request records contained a counter. The startup log did not report the resolved engine setting. This comparison uses the recorded launch arguments and the raw response counters.

## Which grades changed?

The positions are one-based in the original test order. Of 49 questions with a text difference, 46 kept the same grade. The remaining three explain the one-point difference.

| Position | A, both runs | B, both runs | Review against the target |
|---|---|---|---|
| 3 | Correct | Incorrect | Both completed with different final numbers. |
| 14 | Incorrect | Correct | A hit 512 tokens mid-solution. The numeric scorer read a step number. B completed correctly. |
| 45 | Incorrect | Correct | Both completed with different final numbers. |

At position 63, B hit the length limit and both paths were wrong. The primary result includes **all 100 questions**. As a sensitivity check, excluding both length-affected positions gives **78/98 on each path**. The two remaining grade changes cancel in the totals. This single model and ordered subset cannot establish a general direction or magnitude of accuracy change.

## Check the arithmetic offline

- [Ordered observations](observations.csv) contain the grade, length-stop indicator and number of reused tokens for each pass, plus equality indicators derived from comparisons of full answer digests.
- [CacheCheck output](aggregate.json) contains the original aggregate counts. Exit 1 means a repeated score difference. All four passes completed.
- [Interactive report](CacheCheck-GPU-report.html) can be downloaded and opened in a browser. It runs offline.

From the repository root with Python 3.9 or later, run

```sh
cd cachecheck-inspect-gsm8k
python3 -IB verify.py
```

The checker verifies [file digests](SHA256SUMS) and recomputes the counts from the redacted table. No GPU, network access or extra packages are required. The raw questions, completions, request IDs, server logs and private manifests are omitted. The table supports arithmetic checks. An independent test of server behavior requires a new run.

## Reproduce the evaluation

[Download the frozen kit](CacheCheck-Inspect-pilot.zip) or use the identical [pilot directory](pilot/). Read the [pre-run protocol](pilot/PROTOCOL.md), [setup guide](pilot/setup/README.md) and [launcher instructions](pilot/README.md). The kit preserves the original pre-run text, including a separately labeled simulated rehearsal. The results above are from the subsequent GPU run. The kit ZIP has SHA-256 `070b17a5ca222e585ecfb5f9be732030e803ba28b7f07ea27f422014a864e692`.

| Component | Tested configuration |
|---|---|
| Server | One RTX 4090, 24 GB, NVIDIA driver 595.112.07, Ubuntu 24.04, CPython 3.12.3, Torch 2.14.0+cu130, vLLM 0.33.0 |
| Provider | [Inspect 0faeb24](https://github.com/UKGovernmentBEIS/inspect_ai/tree/0faeb24835dff5859402a97dada507f39a7d198d) |
| Evaluation | [Inspect Evals 4a585c7](https://github.com/UKGovernmentBEIS/inspect_evals/blob/4a585c76ec67397e99b6331ef4aad1dd2060bb74/src/inspect_evals/gsm8k/gsm8k.py), [GSM8K cc7b047](https://huggingface.co/datasets/openai/gsm8k/tree/cc7b047b6e5bb11b4f1af84efc572db110a51b3c), original numeric scorer |
| Model | [Qwen2.5-3B-Instruct aa8e725](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1), BF16 |
| Generation | 10 shuffled training examples with seed 42, temperature 0, generation seed 42, maximum 512 tokens, one request at a time, no retries |
| Verification | [llm-cachecheck 0.4.0](https://pypi.org/project/llm-cachecheck/0.4.0/), [pinned dependencies](pilot/setup/requirements.txt) |

Four separate preflight requests produced cached-token counts of 0 then 240 on A and 0 then 0 on B. The study required at least 90 questions with stable repeats and measured exposure. There were 99. The first question was cold on every pass. The operator matched all 404 raw response IDs to their records, reconstructed the private table from the logs, and reproduced all 400 grades locally using the pinned Inspect scorer.

The plan was frozen privately before this GPU run. The same questions had previously been exercised in a separate llama.cpp study using a different model format, prompt and scorer. These observations document one evaluation setup. The run was conducted by the tool author and has not been independently replicated.
