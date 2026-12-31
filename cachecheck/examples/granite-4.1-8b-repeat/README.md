# Granite 4.1 8B: the same 120 questions, asked again

SimpleDirect published [a test](https://www.getsimpledirect.com/blog/same-model-same-seed-different-text) in which 39 of 120 replies changed when the server reused stored prompts. The article says each check used one server, “so I’d want to see it repeated.” This folder repeats it on another computer.

| Replies that differ, of 120 | SimpleDirect, [series 1](https://github.com/getsimpledirect/vinci-technical-reports/tree/e2bc601e577eb9f5f3b4990b4ad79c09827fdf47/reports/same-seed/short-series/replies/series-1) | Round 1 | Round 2 |
|---|---:|---:|---:|
| Caching on, first pass against caching off | 0 | 0 | 0 |
| Caching on, first pass against second | 39 | 48 | 48 |
| Caching on, second pass against a later one | 0 | 0 | 0 |
| Caching off, first pass against second | 0 | 0 | 0 |

With caching on, the server reported 0 cached tokens on the first pass. On the second and third pass all 120 requests reused stored prompts, 7,008 of 7,942 prompt tokens per pass. With caching off, every request reported 0. Round 2 ran on fresh servers and gave exactly the replies of round 1.

## Two final answers changed

In 31 of the 48 pairs both replies finished within 256 tokens. The final answer stayed the same in 29. In two it went from right to wrong.

| Question | Correct | SimpleDirect, first and second pass | Here, first and second pass |
|---|---:|---|---|
| doc 2, profit on a house, in dollars | 70,000 | [70,000](https://github.com/getsimpledirect/vinci-technical-reports/blob/e2bc601e577eb9f5f3b4990b4ad79c09827fdf47/reports/same-seed/short-series/replies/series-1/a1.jsonl#L3), [70,000](https://github.com/getsimpledirect/vinci-technical-reports/blob/e2bc601e577eb9f5f3b4990b4ad79c09827fdf47/reports/same-seed/short-series/replies/series-1/a2.jsonl#L3) | 70,000, **195,000** |
| doc 102, glasses of water | 26 | [24](https://github.com/getsimpledirect/vinci-technical-reports/blob/e2bc601e577eb9f5f3b4990b4ad79c09827fdf47/reports/same-seed/short-series/replies/series-1/a1.jsonl#L103), [24](https://github.com/getsimpledirect/vinci-technical-reports/blob/e2bc601e577eb9f5f3b4990b4ad79c09827fdf47/reports/same-seed/short-series/replies/series-1/a2.jsonl#L103) | 26, **24** |

The 195,000 reply also appears in two of SimpleDirect's own runs, [e2](https://github.com/getsimpledirect/vinci-technical-reports/blob/e2bc601e577eb9f5f3b4990b4ad79c09827fdf47/reports/same-seed/short-series/replies/series-2/e2.jsonl#L3) and [f7](https://github.com/getsimpledirect/vinci-technical-reports/blob/e2bc601e577eb9f5f3b4990b4ad79c09827fdf47/reports/same-seed/short-series/replies/series-3/f7.jsonl#L3), identical in all 680 characters. Those runs had caching off and 48 requests at once. Here it was one request at a time and 48 cached prompt tokens.

The final answers were compared by reading the replies, not by a marking script. Most of these short replies don't use the `####` marker that SimpleDirect's larger tests look for.

**Limits.** One computer, one model, 120 math questions. Two changed answers don't show a trend. 27 of the 48 questions are among SimpleDirect's 39, and the first replies are equal on 71 of 120, so this repeats the pattern, not the exact texts.

## Check it without a GPU

```bash
python3 recount.py
```

To look for the same replies in SimpleDirect's files, add the path to a copy of [their repository](https://github.com/getsimpledirect/vinci-technical-reports):

```bash
python3 recount.py /path/to/vinci-technical-reports/reports/same-seed
```

## Run it again

You need vLLM 0.27.1 and a 24 GB GPU. One round took about 45 minutes on an RTX 4090.

```bash
pip install llm-cachecheck==0.17.1
mkdir my-round

llm-cachecheck repeat prompts.jsonl --base-url http://127.0.0.1:8000 \
  --model ibm-granite/granite-4.1-8b --passes 3 --at-once 1 \
  --temperature 0 --seed 0 --max-tokens 256 --show-controls \
  --start "vllm serve ibm-granite/granite-4.1-8b --revision 1504002f650e656a0a3789d99574df12e3e94ed0 --host 127.0.0.1 --port 8000 --dtype bfloat16 --enable-prompt-tokens-details --max-model-len 4096 --kv-cache-memory-bytes 6657199309" \
  --cache-off=--no-enable-prefix-caching --out my-round/report.json
```

Exit code 1 means that replies changed. The report is saved either way. Use a new folder for each round.

The context length (4,096) and the memory for stored prompts (6.2 GiB) were chosen to fit the RTX 4090. SimpleDirect doesn't state its values or its GPU.

## Files

- `round-1`, `round-2`: every reply in `report.json`, and the two server logs. The errors at the end of each log come from stopping the server after the last reply.
- `prompts.jsonl`: the first 120 GSM8K test questions in SimpleDirect's order, under OpenAI's [MIT licence](GSM8K-LICENSE).
- `versions.txt`, `packages.txt`, `SHA256SUMS`
