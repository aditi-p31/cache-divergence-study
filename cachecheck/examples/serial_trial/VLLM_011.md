# Preserve measured zeros in a vLLM 0.11.0 research build

**You may not need this.** [`llm-cachecheck-repeat`](../../REPEAT.md) reads the server's own token
counters and needs no change to vLLM. This page is for the strict paired trial.

The [v0.11.0 nonstreaming chat handler](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/entrypoints/openai/serving_chat.py)
tests the truth value of the cached-token count before emitting details.
That skips zero. The [V1 scheduler](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/sched/scheduler.py)
records the count, and the [output processor](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/engine/output_processor.py)
passes it into request outputs. Confirm this path is actually in use on your
build. The CLI flag alone cannot recover readings from historical logs.

## Options for a new trial

If the engine already logs per-request counts, join them locally to the
original replies by unique request ID. Verify one-to-one coverage, flag any
conflicting values and retain both originals. Use the row schema in the
[serial guide](README.md#use-your-own-runner). Global hit rates, timing
differences and a disabled launch flag cannot replace a missing count.

Otherwise, the following optional recipe prepares a **new file** for review
from an exact source match. Run it in a disposable checkout with Python
3.10+ from the root of the vLLM v0.11.0 tree. It neither imports vLLM nor
edits the installed server. The only intended change is testing for a
present counter so zero can be serialized. Streaming is outside this protocol.

```python
from hashlib import sha256
from pathlib import Path

path = Path("vllm/entrypoints/openai/serving_chat.py")
source = path.read_bytes()
expected = "a123f6702837c1061dbda89ade98a7c04b34f8ed787dd8c724d7eeeee2c78f06"
guard = b"if self.enable_prompt_tokens_details and final_res.num_cached_tokens:"
if sha256(source).hexdigest() != expected or source.count(guard) != 1:
    raise SystemExit("Source differs. Review your own handler before proceeding.")
instrumented = source.replace(guard, guard[:-1] + b" is not None:")
compile(instrumented, str(path), "exec")
with Path("serving_chat.instrumented.py").open("xb") as output:
    output.write(instrumented)
print(sha256(instrumented).hexdigest())
```

Inspect the one-line diff and record both digests. If approved for your
lab, use the reviewed file in place of the handler in an isolated copy of
the image. Use that same copy for both arms. Label the result as an
instrumented follow-up and keep the original image available.

## Verify before measuring

- Confirm the active server file matches the reviewed digest. Record the
  actual engine version, model revision and effective flags.
- Use `--enable-prompt-tokens-details` in both sessions. Check the installed
  server's help for the positive and negative forms of
  [the prefix caching switch](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/engine/arg_utils.py).
  Start each session separately, with `--enable-prefix-caching` for on and
  `--no-enable-prefix-caching` for off where supported.
- On disposable sessions, use a repeated, sufficiently long, identical
  prompt. Compare engine readings against the raw response on a first call,
  repeat and disabled call. Require a measured zero, positive value and
  measured zero in that order. Run the [preflight](README.md#verify-the-counters-first).
  Missing, negative, contradictory or otherwise unverified readings stop the trial.
- Restart from clean processes for the actual comparison. Do not reuse the
  preflight cache. Preserve the unmodified scoring code and ranking format.

The recipe checks source identity and syntax only. A successful local
preflight, verified engine counts and independently confirmed serving settings
are still required for this experiment.
