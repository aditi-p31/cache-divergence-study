"""Run the aggregate CLI on the included archived responses, entirely offline."""
import contextlib
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if __package__ == "llm_cachecheck":
    import llm_cachecheck as cachecheck
else:
    sys.path.insert(0, str(HERE.parent))
    import cachecheck


def responses(report):
    # Two pairs of warm-up and hit, followed by two recomputations per probe.
    for row in report["probes"]:
        sequence = [row[key][i] for i in range(2) for key in ("turn1", "cache_path")]
        for answer in sequence + row["recompute_path"]:
            yield {
                "choices": [{"message": {"content": answer["content"],
                                          "reasoning": answer.get("reasoning")},
                             "finish_reason": answer["finish_reason"]}],
                "usage": {"prompt_tokens": answer["prompt_tokens"],
                          "completion_tokens": answer["completion_tokens"],
                          "prompt_tokens_details": {"cached_tokens": answer["cached_tokens"]}},
            }


def replay(report):
    """Recheck a complete archive of built-in probes using the default tolerances."""
    stream = responses(report)

    def offline(url, *args):
        return report["server_props"] if url.endswith("/props") else next(stream)

    argv = ["--base-url", "http://example.invalid", "--mode", report["mode"],
            "--n", str(len(report["probes"])), "--share-only", "--out", "-"]
    if report["mode"] == "two-servers":
        argv.extend(["--nocache-url", "http://control.invalid"])
    with patch.object(cachecheck, "http_json", offline), contextlib.redirect_stdout(io.StringIO()) as output:
        status = cachecheck.main(argv)
    summary = json.loads(output.getvalue())
    if next(stream, None) is not None:
        raise ValueError("unused responses")
    return status, summary


def main():
    archive = json.loads((HERE / "qwen2.5-3b-q4km_metal_b12138.json").read_text(encoding="utf-8"))
    code, aggregate = replay(archive)
    if code != 1 or aggregate["summary"]["probes_verified"] != 20 or aggregate["summary"]["probes_diverged"] != 3:
        sys.exit("The replay differs from the archived result.")
    print(json.dumps({"source": "offline_replay", "aggregate_exit_code": code, "report": aggregate}, indent=2))


if __name__ == "__main__":
    main()
