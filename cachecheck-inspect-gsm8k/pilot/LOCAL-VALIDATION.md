# What has been tested

The local engineering rehearsal used published llm-cachecheck 0.4.0, the pinned Inspect and Inspect Evals code, actual GSM8K data, ten seeded training examples and the original numeric scorer. It exercised the managed server launcher and raw HTTP capture on loopback with a simulated server. The model, GPU checks and token counts were simulated. No external operator participated.

Each preflight had two synthetic responses. The 400 study responses included two deliberate grade changes in opposite directions. In both A passes the first request returned zero cached tokens and the next 99 returned positive counts. All 200 B responses reported zero. The evaluator detected both changes even though both total accuracy differences were zero. These are test fixtures and carry no model-performance information.

The rehearsal caught two setup issues before use on a GPU. An offline dataset cache name differed from the prepared name. The verifier now checks the cached rows against the pinned Parquet files before creating a local alias. A missing data file for another task interrupted global Inspect Evals discovery. The launcher explicitly registers the pinned GSM8K task.

The actual Linux GPU environment, model file loading, vLLM flags, cache behavior and evaluation scores still require live confirmation. A separate llama.cpp test on a Mac uses a different engine, a quantized checkpoint, a different prompt and a different scoring rule. Keep those results separate from this protocol.
