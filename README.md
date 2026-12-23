# Your prompt cache can change your model's answers

[![Paper](https://img.shields.io/badge/paper-IEEE%20Access-00629B)](https://doi.org/10.1109/ACCESS.2026.3749922)
[![PyPI](https://img.shields.io/pypi/v/llm-cachecheck)](https://pypi.org/project/llm-cachecheck/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23633820.svg)](https://doi.org/10.5281/zenodo.23633820)

Prompt caching is on by default in vLLM, SGLang and llama.cpp. It saves time, and it can quietly change what the model says. Here you find the tool that checks your server and the study that measured the effect.

## Check your server with CacheCheck

```sh
pip install llm-cachecheck
llm-cachecheck-demo                                        # offline, takes seconds
llm-cachecheck --base-url http://127.0.0.1:8080            # your llama.cpp server
```

It asks each question with and without the cache and tells you how many answers changed. On vLLM 0.33.0 it was 14 of 20.

**[Get started](cachecheck/README.md)** · **[Try it in your browser](https://huggingface.co/spaces/aditiPatodiya/cachecheck)** · works with vLLM, SGLang, llama.cpp, Ollama and LiteLLM

## What the study found

- The cache changed the course of **37.4%** of agent conversations with 16-bit weights (F16) and **82.5%** with 4-bit weights (Q4_K_M).
- With the cache off, repeated runs gave exactly the same tokens.
- It still happens on newer releases: 58 of 80 conversations on llama.cpp v0.9.0 and 48 of 80 on vLLM 0.33.0. ([November 2026 check](CURRENCY_CHECK_2026-11.md))

Measured with Qwen2.5-7B on llama.cpp, as a mean over ten server histories. The November check used one.

**[Read the paper](https://doi.org/10.1109/ACCESS.2026.3749922)** ([free preprint](https://arxiv.org/abs/2609.04748)) · **[Read the short version](posts/prompt-cache-changes-answers/README.md)** · **[Reproduce every number](REPRODUCING.md)**

## Cite

If this helps your work, please cite the paper:

```bibtex
@article{patodiya2026samerequest,
  title   = {Same Request, Different Answer: Quantization Amplifies
             Cache-Induced Divergence in LLM Serving},
  author  = {Patodiya, Aditi},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3749922},
  note    = {Early Access},
  url     = {https://doi.org/10.1109/ACCESS.2026.3749922}
}
```

To cite the harness and data themselves, use the software DOI
[10.5281/zenodo.23633820](https://doi.org/10.5281/zenodo.23633820), which covers all versions.
The release cited in the paper (tag `resubmission-2026-10`, commit `bc0551d`) is
[10.5281/zenodo.23633821](https://doi.org/10.5281/zenodo.23633821).

```bibtex
@software{patodiya2026cachedivergence,
  title   = {cache-divergence-study: measurement harness and dataset for
             prompt-cache divergence in LLM serving},
  author  = {Patodiya, Aditi},
  year    = {2026},
  doi     = {10.5281/zenodo.23633820},
  url     = {https://doi.org/10.5281/zenodo.23633820}
}
```

GitHub's "Cite this repository" button (from `CITATION.cff`) emits the same
citation in BibTeX and APA.

## License

Code is released under the MIT License (see `LICENSE`). The measurement
dataset (`results/`, `results-repair/`, `results-revision/`, `findings.json`,
`repair_findings.json` and the revision findings files) is released under
CC BY 4.0. Benchmark data remains under its original license.

Made by Aditi Patodiya. More tools: [LLM evaluation toolkit](https://aditi-p31.github.io/llm-evaluation-toolkit/).
