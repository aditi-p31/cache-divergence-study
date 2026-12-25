# Do your answers repeat, and is the cache the reason?

You asked the same prompts several times, at temperature 0, and a few answers changed. This command asks them again, once with prompt caching on and once with it off, and shows which answers move.

It starts and stops your server by itself, so each run begins with an empty cache.

```bash
pip install -U llm-cachecheck
```

**1. Put your prompts in a file,** one per line. `group` is optional. Use it to compare the prompts that changed with a few that did not:

```json
{"id": "p1", "group": "changed", "prompt": "Rank these three answers. ..."}
{"id": "p2", "group": "control", "prompt": "Rank these three answers. ..."}
```

**2. Run it.** Give the command that starts your server, and the flag that turns its cache off:

```bash
llm-cachecheck repeat prompts.jsonl --model MODEL --passes 5 \
    --base-url http://127.0.0.1:8000 \
    --start "vllm serve MODEL --port 8000 --generation-config vllm" \
    --cache-off="--no-enable-prefix-caching"
```

You see every prompt, and a summary like this:

```text
Cache on: 6 prompts, 5 passes
  p1 pass 1 differs, the later ones agree   cached tokens 0, then 912
  ...
3 of 6 prompts changed their answer between passes with the cache on, 3 of them only on pass 1.
0 of 6 prompts changed their answer between passes with the cache off.
```

This example shows the form only. It is not a measurement.

| Exit code | Meaning |
|---|---|
| 0 | Every answer repeated, and the cache changed none |
| 1 | An answer changed |
| 2 | No verdict. The screen says why |

## Change it to fit

| You want to | Do this |
|---|---|
| Compare only a ranking, label or score | `--answer "Ranking: (.*)"` |
| Turn thinking off | `--no-thinking` |
| Send your exact request | use `"request": {...}` in place of `"prompt"` |
| Test under load | `--at-once 8` |
| Use SGLang | `--cache-off="--disable-radix-cache"`, and start it with `--enable-cache-report` |
| Use llama.cpp | `--in-a-row --cache-off="--no-cache-prompt"` |
| Use oMLX on a Mac | `--in-a-row --cache-off="--no-cache"`, with an empty cache folder. [Example with 12 prompts](examples/omlx/README.md) |
| Use a server that already runs | leave out `--start` and `--cache-off` |

## Good to know

- **Older vLLM versions, such as 0.11.0,** do not report a cached-token count of zero. The command then reads the token counters at `/metrics`, before and after each request. On a real 0.11.0 server these counters matched every request that we checked. We have not run this whole command on that version yet.
- **Give the server no other traffic.** Otherwise those counters do not count.
- **`--cache-off` starts the same command with one more flag.** If your answers also change without the cache, something else is moving them.
- **The report holds your answers.** The block at the end of the screen holds only counts, so you can share it.
