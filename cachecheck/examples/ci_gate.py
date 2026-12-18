"""Exercise a deployment check offline with synthetic cache hits and cold controls."""
import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from unittest.mock import patch


def synthetic_pair(tool, folder, build, divergent):
    # Only the transport is replaced. Each probe has two prime/hit pairs,
    # then two cold requests. The two builds diverge on different probes.
    calls = iter(range(12))

    def offline(url, body, *args):
        if body is None:
            return {"total_slots": 1, "build_info": build}
        probe, step = divmod(next(calls), 6)
        hit = step in (1, 3)
        content = "synthetic reply B" if hit and probe == divergent else "synthetic reply A"
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12 if step in (0, 2) else 40,
                          "completion_tokens": 8,
                          "prompt_tokens_details": {"cached_tokens": 19 if hit else 0}}}

    report, manifest = (str(folder / (build + ext)) for ext in (".json", ".private"))
    with patch.object(tool, "http_json", offline), redirect_stdout(io.StringIO()):
        code = tool.main(["--base-url", "http://example.invalid", "--api-key", "",
                          "--n", "2", "--share-only", "--out", report,
                          "--private-manifest", manifest, "--model-sha256", "0" * 64,
                          "--environment-id", "synthetic-runner"])
    if code != 1 or next(calls, None) is not None:
        raise ValueError("unexpected synthetic diagnostic")
    return report, manifest


def run(tool, compare, enforce=False):
    try:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            before = synthetic_pair(tool, folder, "b100", divergent=0)
            after = synthetic_pair(tool, folder, "b101", divergent=1)
            with redirect_stdout(io.StringIO()) as output:
                code = compare.main([*before, *after, "--allow-engine-change"])
            result = json.loads(output.getvalue())
            if not (code == 1 and result["status"] == "new_divergence"
                    and result["engine_changed"] and result["probes_compared"] == 2
                    and result["baseline_diverged"] == result["candidate_diverged"] == 1
                    and result["newly_divergent"] == result["no_longer_divergent"] == 1):
                raise ValueError("unexpected comparison")
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        print(json.dumps({"synthetic": True, "status": "example_failed"}))
        return 2
    print(json.dumps({"synthetic": True, "gate_exit": code, **result}, sort_keys=True))
    return code if enforce else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enforce", action="store_true",
                        help="return the expected regression exit 1 instead of self-test exit 0")
    args = parser.parse_args()
    try:
        import llm_cachecheck
        from llm_cachecheck import compare
    except ImportError:
        parser.error("Install llm-cachecheck from this checkout in the current Python environment.")
    raise SystemExit(run(llm_cachecheck, compare, args.enforce))
