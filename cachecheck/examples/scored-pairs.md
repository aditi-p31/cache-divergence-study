# Did the score change?

Use Python 3.8+ from the `cachecheck/` directory. The script needs no model, network or extra package.

```sh
python3 examples/scored_pairs.py examples/gsm8k-500.csv --expected 500
```

Of the 500 paired items, 227 changed text. Correctness changed on 12 items. The cache-hit answer alone was correct on 9 and the recomputed answer alone was correct on 3. Both were correct on 450. Neither was correct on 38. That gives 453/500 for recomputation and 459/500 for hits, a difference of +1.2 percentage points. This describes a single archived configuration. Other tasks and configurations can move in either direction.

## Import scores from your evaluation

Choose one run, a fixed set of questions, a deterministic scorer and a planned sample size before inspecting differences. Verify the same item, prompt, decoding and scorer on each side. Check exposure, repetition and server settings against the original logs. Save the original logs privately. The importer cannot establish any of these conditions from scores alone.

Export a UTF-8 CSV with the exact header below. One row contains the two results for a single item. Use the same nonempty run ID throughout and a unique nonnegative integer for each item. Use 1 for true and 0 for false in every other column. Compare the full answer strings before extracting the final answers. Keep truncations in the denominator. The illustration below is synthetic.

```csv
run,item_idx,recompute_correct,cache_hit_correct,texts_identical,recompute_truncated,cache_hit_truncated
trial,0,1,1,0,0,0
trial,1,0,1,0,0,0
```

Run `python3 examples/scored_pairs.py my-scores.csv --expected 2` for that illustration. Replace 2 with the actual number planned. A valid summary exits 0 irrespective of which side scored higher. Mixed runs, missing values, duplicate IDs, mismatched counts and conflicting scores for identical text stop the import. Review coverage separately if items are missing. An aggregate cannot recover individual scores from a CacheCheck probe report.

## Source and license

`gsm8k-500.csv` is an attributed selection from Aditi Patodiya (2026), [Same Request, Different Answer](https://doi.org/10.1109/ACCESS.2026.3749922), [GSM8K bridge data](https://huggingface.co/datasets/aditiPatodiya/cache-divergence-llm-serving/blob/287d71dd5fabf835c2e28dc072e139b98e225595/data/gsm8k_bridge.parquet), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source SHA-256 `76170453c54ed2acb4b6937c19b1ba41f1e348b5560ab2e632eaaada557172e8`.

Filter the original table to `bridge-qwen7b-q4km-n500`, retain the seven named columns and convert booleans to 0/1. This excludes the overlapping 200-item run. No prompts, answers or gold labels were copied. The single-turn GSM8K evaluation used the earlier host cache settings. Keep these scores separate from the two-turn probe replay and from other environments.
