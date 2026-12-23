# The first real run with Anthropic

`llm-cachecheck-hosted` was run for real [with OpenAI only](../../reference/HOSTED.md#real-runs). This is
the smallest run that shows whether it works with Anthropic: one probe on one model. It has not been
made yet.

Work in the folder `cachecheck/` and put your own key in `ANTHROPIC_API_KEY`. The key is not
written to any file.

1. Look at the plan. This sends nothing:

   ```sh
   python3 hosted.py --provider anthropic --model claude-haiku-5-5 --n 1 --prompt-tokens 600 --max-tokens 256 --max-calls 13 --extra-body '{"thinking": {"type": "disabled"}}' --dry-run
   ```

2. Send the calls. These cost money:

   ```sh
   python3 hosted.py --provider anthropic --model claude-haiku-5-5 --n 1 --prompt-tokens 600 --max-tokens 256 --max-calls 13 --extra-body '{"thinking": {"type": "disabled"}}' --save first_real_run/calls --out first_real_run/report.json --yes
   ```

**What it sends.** One made-up list of crates with two questions about it. Nothing of yours. The
calls are an opening question, and then the second question five times: miss, write, hit, miss,
hit. If the hits differ from the misses, these five calls are sent once more, without the opening.

**Largest size.** Six calls are planned, 11 if the answers differ, and never more than 13 are sent. At
most 48,887 input tokens and 3,328 output tokens. The estimate for the input is about 8,300 tokens.

**Why these settings.** The page on prompt caching gives a minimum of 512 tokens for this model.
The page on thinking says that this model can work without it. Both were read on 2026-12-21. The plan
notes that the probe looks shorter than 4,096 tokens, the largest minimum of this provider. That
is expected here.

**What this size can show.** That the requests are accepted, that the usage numbers prove the misses
and the hits, and what it costs. It cannot show whether the cache changes answers. With one probe, a
model that answers yes or no and changes one answer in ten by chance gives exit 1 in 0.01% of runs and
exit 0 in 65.6%. If it changes half of its answers, exit 1 comes in 0.78% and exit 0 in 12.5%. These
numbers are from the formula in `chance.py`. A result needs `--n 5 --repeats 3`: see "Chance" in
[reference/HOSTED.md](../../reference/HOSTED.md).

**What to keep.** The whole folder `first_real_run/`:

- `report.json` has the verdict and all usage numbers;
- `report.md` is the short form;
- `calls/` has the requests and responses, without the key and without the response ids, and
  `cachecheck-run.json`, which says how many probes were planned and whether the run stopped.

**How to read it.**

| Exit | What it means for this first run |
|---|---|
| 0 or 1 | The two misses reported 0 tokens read and the two hits more than 0. The command works with this provider. Exit 1 also means that the answer on the hit differed in this one probe, twice in the same way. That can still be chance. Exit 0 is no proof that the cache changes nothing. |
| 2 | Look at the line of the probe. It gives the tokens read. If it says DIFFERENT and the second test did not confirm it, the requests and the usage numbers worked, and the difference proves nothing. If it says that a path did not repeat, but shows 0 for the misses and more than 0 for the hits, the requests and the usage numbers worked and the model varied. Any other reason is something to fix. |

Then check the saved calls. This needs no key and must give the same outcome, also after a
stopped run:

```sh
python3 hosted.py --provider anthropic --from-responses first_real_run/calls --out first_real_run/offline.json
```

After the run, add its date, model, result and limits to "Real runs" in `reference/HOSTED.md`, and
correct the sentence about real runs there, in `HOSTED.md` and in `README.md`. One run with one
provider says nothing about the others.

For another provider, use its commands from [reference/HOSTED.md](../../reference/HOSTED.md) with `--n 1` and add
`--save`.
