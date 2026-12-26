# A two-request CPU experiment with llama.cpp

Can two requests overlap without sharing a batch? Can the model receive
both in one call and still split them internally? This optional experiment
tests both cases with two fixed prompts. It runs the native library in
fresh processes and records each sequence from tokenization through greedy
sampling. It opens no sockets and downloads nothing.

## Prerequisites

- Python 3.8+ and a C++17 compiler. Tested on macOS arm64 with Apple Clang.
- The [llama.cpp b12138](https://github.com/ggml-org/llama.cpp/releases/tag/b12138)
  dynamic libraries and headers from the [matching revision](https://github.com/ggml-org/llama.cpp/tree/f7b41cca4fecc8164c7ea45bfb55dfff7633842f).
  Keep the library, headers and companion binaries from the same revision.
  A different C ABI can crash the program. The check on the library version
  string alone cannot verify its commit.
- A local Qwen2.5 Coder 0.5B Instruct Q4_K_M GGUF file with SHA-256
  `20693aeb02c63304e263a72453b6ab89e1c700a87c6948cac523ac1e6f7cade0`.
  The capture checks this exact fixture. No other weights are supported here.
- CacheCheck 0.14.0 for the offline checks. In a fresh virtual environment
  run `python -m pip install llm-cachecheck==0.14.0`.

## Capture

Set `LLAMA_SRC` to the absolute path of the matching source tree,
`LLAMA_LIB` to the directory containing the shared libraries and
`MODEL` to the GGUF file. Confirm the companion `llama-server --version`
identifies build 12138, commit `f7b41cca4`. From this example directory
on macOS, use a new private destination.

```sh
umask 077
RUN_DIR=$(mktemp -d)
clang++ -std=c++17 -O2 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  scheduler.cpp -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama -o "$RUN_DIR/scheduler"
python3 -IB capture.py "$RUN_DIR/scheduler" "$MODEL" "$RUN_DIR/runs"
```

Keep the entire output private. It contains local paths, request and answer
token IDs, text fragments and identifiers. A failed command can leave a
partial capture. Use a fresh directory for a new attempt.

Each directory contains a separate plan. A preparation process tokenizes
the prompts and exits without inference. The script saves the plan digest
before collecting two serial and two shared launches in S C C S order.
A fifth launch interleaves single-sequence calls as a negative control.
Each process loads the model once and uses one CPU context with two slots.
The two requests each generate eight tokens, with one token fed back after
each sample except the last.

| Directory | Order | Prior KV per sequence | Maximum internal partition size |
|---|---|---:|---:|
| `cold` | Red then green | 0 | 512 |
| `reverse` | Green then red | 0 | 512 |
| `warm` | Red then green | 16 | 512 |
| `warm-reverse` | Green then red | 16 | 512 |
| `micro1` | Red then green | 0 | 1 |

In a warm trial, a separate setup call populates the first 16 positions of
each sequence before either measured attempt starts. The scheduler checks KV
position ranges and the exact subsequent token positions. This explicitly
seeds the local context. It cannot establish automatic server cache hits.

## Check the captures

Use the digest recorded before collection. Keep the original pin separately
when transferring a capture. A pin stored beside a mutable plan provides
limited protection.

```sh
d="$RUN_DIR/runs/cold"
llm-cachecheck concurrency check "$d/plan.json" \
  "$d/micro/serial1.json" "$d/micro/shared1.json" \
  "$d/micro/shared2.json" "$d/micro/serial2.json" \
  --plan-sha256 "$(cat "$d/pin.txt")" --require-shared-microbatches --require-shared-decode
```

In the reference cold run, eight calls included both sequences. Seven of
those fed back generated tokens. All eight also shared internal partitions.
The two outputs matched their respective serial controls. Other machines
may produce different tokens. Run each directory separately.

- With `d="$RUN_DIR/runs/micro1"`, the same strict command should exit 2. Every
  internal partition contains only one token. Omit
  `--require-shared-microbatches` to check logical batching alone.
- For logical records without internal partition data, remove `micro/`
  from all four paths and omit `--require-shared-microbatches`.
- Overlapping activity with no joint model call should also exit 2.

```sh
llm-cachecheck concurrency validate "$d/plan.json" "$d/micro/split.json" \
  --plan-sha256 "$(cat "$d/pin.txt")"
```

## What the records mean

The scheduler records successful `llama_decode` calls after synchronization.
The converter compares the submitted token, position, sequence ID and output
flag with the library's [debug records](https://github.com/ggml-org/llama.cpp/blob/f7b41cca4fecc8164c7ea45bfb55dfff7633842f/src/llama-batch.cpp).
It distinguishes the input dump from the subsequent `ubatch_add` partitions.
For this fixed workload it requires exact row order and complete coverage.
This parser is specific to the pinned revision, model and prompts.

The settings digest covers the scheduler and loaded library file hashes,
model hash and execution parameters. Input and output digests use compact
JSON arrays of token IDs. Time is measured on a process-local monotonic
clock. Debug logging adds overhead. The reports support comparisons of
observed token IDs and scheduler grouping. They cannot show simultaneous
hardware execution, production latency, answer quality or a causal effect
of caching.
