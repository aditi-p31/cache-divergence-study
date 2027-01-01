# Cache hits on vLLM 0.36.0, January 2027

Does a cache hit still change replies on vLLM 0.36.0? Yes, in the longer ones. With `VLLM_BATCH_INVARIANT=1`, none changed.

| One request at a time, cache off against a cache hit | Default | Batch-invariant mode |
|---|---|---|
| Three sentences and a number | 19 of 64 changed | 0 of 64 |
| One number only | 0 of 60 changed | 0 of 60 |
| Cache off, run twice | 0 of 128 changed | not run |

Sending 32 requests together also changed replies, with the cache on (18 of 128) and off (22 of 128). In batch-invariant mode none changed.

"Changed" means that the text is not identical. It does not mean that the answer got worse.

## Setup

- vLLM 0.36.0, Qwen2.5-7B-Instruct BF16 (revision `a09a354`), one RTX 4090, temperature 0, vLLM's own prefix cache.
- 128 invented questions about four stock lists of about 810 tokens each. Half ask for a number only, half for three sentences and a number.
- Four number questions came first on their list and had no cache hit. They are left out of the first two rows.

## Files

- [`batch_check.py`](batch_check.py) ran the model, and [`make_prompts.py`](make_prompts.py) wrote [`prompts.jsonl`](prompts.jsonl).
- `default-*.json` and `invariant-*.json` hold every reply.
- `python3 count.py` prints the counts in [`RESULT.txt`](RESULT.txt). It needs no GPU.

One model and one GPU. Other models and hardware can behave differently. The effect is described in [Same Request, Different Answer](https://doi.org/10.1109/ACCESS.2026.3749922).
