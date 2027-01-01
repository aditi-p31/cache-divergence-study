"""One vLLM engine: every prompt alone, then the 32 prompts of each list in one generate() call, as MaxText does.

batch_check.py PROMPTS.jsonl OUT.json --caching on|off [--alone 1] [--together 3] [--only N]
Start it once per setting. Set VLLM_BATCH_INVARIANT=1 in the environment for vLLM's batch invariant mode.

The engine runs inside this process (VLLM_ENABLE_V1_MULTIPROCESSING=0), as in MaxText's server_manager.py and
vllm_score.py. All prompts of a call are queued before the first step, so the grouping is the same on every run.
The cache is emptied before every call of the "together" rounds. A cached token in the first step of such a call
can only come from blocks that another request fills in that same step: the condition of tpu-inference issue 4038.
"""
import argparse
import json
import os
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"


def groups(rows, only):
    """The prompts of one list stand together in the file. Keep the first `only` of each."""
    found = {}
    for row in rows:
        found.setdefault(row["request"]["messages"][0]["content"], []).append(row)
    return [part[:only] for part in found.values()]


def record(row, out, steps):
    answer = out.outputs[0]
    top = []
    for token, seen in zip(answer.token_ids, answer.logprobs or []):
        other = max(((v.logprob, k) for k, v in seen.items() if k != token), default=(None, None))
        top.append([seen[token].logprob, other[1], other[0]])
    at = getattr(out.metrics, "scheduled_ts", None) or None
    return {"id": row["id"], "tokens": list(answer.token_ids), "text": answer.text, "finish": answer.finish_reason,
            "prompt_tokens": len(out.prompt_token_ids), "cached": out.num_cached_tokens, "top": top,
            "step": steps.index(at) + 1 if at in steps else None,
            "preempted": getattr(out.metrics, "num_preemptions", None)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--caching", choices=("on", "off"), required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--revision", default="a09a35458c702b33eeacc393d103063234e8bc28")
    ap.add_argument("--alone", type=int, default=1, help="rounds with one prompt per call")
    ap.add_argument("--together", type=int, default=3, help="rounds with all prompts of a list in one call")
    ap.add_argument("--only", type=int, help="use the first N prompts of each list")
    ap.add_argument("--kv-bytes", type=int, default=5 << 30)
    args = ap.parse_args()
    if os.path.exists(args.out):
        ap.error("%s exists. Choose a new name" % args.out)
    with open(args.prompts, encoding="utf-8") as fh:
        parts = groups([json.loads(line) for line in fh], args.only)

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    caching = args.caching == "on"
    llm = LLM(model=args.model, revision=args.revision, dtype="bfloat16", max_model_len=4096, max_num_batched_tokens=8192,
              kv_cache_memory_bytes=args.kv_bytes, enable_prefix_caching=caching, disable_log_stats=False)
    tokenizer = llm.get_tokenizer()

    def ask(rows):
        prompts, params = [], []
        for row in rows:
            ids = tokenizer.apply_chat_template(row["request"]["messages"], tokenize=True, add_generation_prompt=True)
            prompts.append({"prompt_token_ids": list(ids["input_ids"] if hasattr(ids, "keys") else ids)})
            # The same fields as MaxText's chat endpoint, plus the two best candidates of each token.
            params.append(SamplingParams(temperature=0.0, max_tokens=row["request"]["max_tokens"], logprobs=2))
        outs = llm.generate(prompts, params, use_tqdm=False)
        if len(outs) != len(rows):
            raise SystemExit("vLLM returned %d answers for %d prompts" % (len(outs), len(rows)))
        steps = sorted({getattr(o.metrics, "scheduled_ts", None) or 0 for o in outs} - {0})
        return [record(row, out, steps) for row, out in zip(rows, outs)]

    def empty():
        if caching and not llm.reset_prefix_cache():
            raise SystemExit("the cache could not be emptied")

    # One "alone" round stands before the grouped rounds. Any further one comes after them, to show a drift.
    plan = [("alone", 1)] + [("together", n + 1) for n in range(args.together)] + [("alone", n) for n in range(2, args.alone + 1)]
    runs, began = [], time.time()
    for mode, number in plan:
        empty()
        rows, t0 = [], time.time()
        for part in parts:
            if mode == "together":
                empty()
                rows += ask(part)
            else:
                for row in part:
                    rows += ask([row])
        runs.append({"mode": mode, "round": number, "seconds": round(time.time() - t0, 1), "rows": rows})
        print("%s %d: %.0f s, %d cached tokens" % (mode, number, runs[-1]["seconds"], sum(r["cached"] or 0 for r in rows)),
              flush=True)
    report = {"caching": args.caching, "batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT", "0") == "1",
              "vllm": vllm.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "model": args.model,
              "revision": args.revision, "began": int(began), "runs": runs,
              "lists": [[row["id"] for row in part] for part in parts]}
    with open(args.out + ".part", "w", encoding="utf-8") as fh:
        json.dump(report, fh)
    os.replace(args.out + ".part", args.out)
    print("Wrote " + args.out)


if __name__ == "__main__":
    main()
