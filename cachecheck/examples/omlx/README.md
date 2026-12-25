# oMLX: the first answer differs from the later ones

You ask [oMLX](https://github.com/jundot/omlx) the same prompt again at temperature 0. The second answer is not the first one. This example shows it with 12 made-up prompts, a small model and one command.

```bash
pip install -U llm-cachecheck
llm-cachecheck repeat prompts.jsonl --model OLMoE-1B-7B-0125-Instruct-4bit \
    --passes 3 --in-a-row --max-tokens 200 \
    --base-url http://127.0.0.1:8321 \
    --start "omlx serve --model-dir MODELS --port 8321 --headless --no-hf-cache --base-path NEW --paged-ssd-cache-dir NEW/cache --paged-ssd-cache-max-size 1GB --memory-guard off" \
    --cache-off="--no-cache"
```

`MODELS` is the folder that holds the [model](https://huggingface.co/mlx-community/OLMoE-1B-7B-0125-Instruct-4bit) (3.9 GB). `NEW` is an empty folder. Use another one for every run, because oMLX keeps its cache on disk.

## Result

oMLX 0.8.9, Apple M2 with 16 GB, macOS 26.5.1, 25 December 2026. The memory guard is off, because it splits long prompts on a small Mac.

| | Prompts that changed after the first pass |
|---|---|
| Cache on | 3 of 12 |
| Cache off | 0 of 12 |
| Cache on, with [this change](first-read.patch) | 0 of 12 |

## Why

The first pass reads the prompt in one part. A cache hit loads the full blocks of 256 tokens and reads only the rest. The numbers differ in the last digits, and in a compressed mixture-of-experts model that can change the next word.

Plain mlx-lm, without a server or a stored cache, gives the same answers when the prompt is split at the same place: 35 of 36.

The change makes the first pass stop at the last full block too. The first read took about 0.12 seconds longer here, for prompts of 340 to 880 tokens. Four of 12 answers still differ from those without a cache. We tried one model, and only the same prompt sent again.
