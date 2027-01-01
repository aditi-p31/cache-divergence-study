# TensorRT-LLM: does the second answer match the first?

[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) reuses cached prompt blocks by default. This command sends 20 built-in prompts three times at temperature 0, with reuse on and then off.

Run it inside NVIDIA's container, on a machine with an NVIDIA card. Port 8000 must be free.

```bash
pip install -U llm-cachecheck
llm-cachecheck repeat --model Qwen/Qwen3-0.6B --passes 3 --in-a-row \
    --base-url http://127.0.0.1:8000 \
    --start "trtllm-serve Qwen/Qwen3-0.6B --host 127.0.0.1" \
    --cache-off="--set kv_cache_config.enable_block_reuse=false"
```

For your own model, change the name in both places. Exit code 1 means that an answer changed.

## Result

TensorRT-LLM 1.4.0rc6, one RTX 4090, 1 January 2027, one request at a time.

| Prompts whose text changed after the first pass | Reuse on | Reuse off |
|---|---|---|
| Qwen3-0.6B, the command above | 17 of 20 | 0 of 20 |
| Qwen3-8B, 80 math questions, first 96 tokens | 29 of 80 | 0 of 80 |

From the second pass on, every answer repeated.

## A setting that removes the difference

An [open pull request](https://github.com/NVIDIA/TensorRT-LLM/pull/21964) adds `FORCE_BATCH_INVARIANT=1`. We copied its three Python files into the same container and set it together with `FORCE_ATTENTION_KERNEL_DETERMINISTIC=1`. Reuse stayed on, and no answer changed: 0 of 20 and 0 of 80. The setting is not in a release yet, and it makes the server slower.

The command compares text. It does not compare the numbers behind it, and a changed text is not always a wrong one.
