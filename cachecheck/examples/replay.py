"""Replay archived diagnostics or a synthetic scored comparison offline."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import textwrap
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


def score_example():
    """Keep warm accuracy flat while a different question starts failing."""
    if __package__ == "llm_cachecheck":
        from . import evaluation, score_gate
    else:
        import evaluation
        from examples import score_gate

    def digest(text):
        return hashlib.sha256(text.encode("ascii")).hexdigest()

    questions = [digest("question-1"), digest("question-2")]
    plan = digest("\n".join(questions))

    def build(missed):
        for pos, question in enumerate(questions, 1):
            runs = {}
            for arm in evaluation.RUNS:
                warm = arm.startswith("A")
                correct = not warm or pos != missed
                runs[arm] = evaluation.observation(
                    digest("prompt-%d" % pos), 80, 64 if warm else 0,
                    digest("answer-%d-%d" % (pos, correct)), "stop", correct)
            yield evaluation.paired_row(pos, question, runs)

    return score_gate.compare(build(2), build(1), 2, plan, min_correct=1)


def passage(text, at, before=60, after=110):
    """The words around the first difference, on one line."""
    start, end = max(0, at - before), min(len(text), at + after)
    while start and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    return ("... " if start else "") + " ".join(text[start:end].split()) + (" ..." if end < len(text) else "")


def show(archive, summary, shown=9):
    """Tell a person what the archived run found. shown is the position of the example."""
    def item(name, text):
        return textwrap.fill(text, 88, initial_indent="  %-11s" % name, subsequent_indent=" " * 13)

    row = archive["probes"][shown]
    at = row["first_difference_char"]
    print("20 saved conversations with Qwen2.5-3B on llama.cpp, checked offline.")
    print("\nSame conversation, same settings, two answers:\n")
    print(item("Request", cachecheck.PROBES[shown][1]))
    print(item("Cache off", passage(row["recompute_path"][0]["content"], at)))
    print(item("Cache on", passage(row["cache_path"][0]["content"], at)))
    print("\nEach answer came back unchanged when the request was repeated.")
    print("Prompt caching changed %d of %d answers." % (summary["probes_diverged"], summary["probes_valid"]))
    print("\nNow try your own server:\n  llm-cachecheck --base-url http://127.0.0.1:8080")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--json", action="store_true",
                        help="print the report as JSON (the default if the output is not a terminal)")
    parser.add_argument("--score-gate", action="store_true",
                        help="show a lost answer and a recovery with unchanged totals")
    args = parser.parse_args(argv)
    if args.score_gate:
        report = score_example()
        counts = report.get("counts", {})
        if (report["exit_code"] != 1 or report["reasons"] or
                any(counts.get(k) != 1 for k in ("warm_losses", "warm_gains", "new_splits",
                                                  "baseline_warm_correct", "candidate_warm_correct"))):
            sys.exit("The synthetic comparison did not reproduce the expected regression.")
        print(json.dumps({"source": "synthetic_score_gate", "report": report}, indent=2))
        return
    archive = json.loads((HERE / "qwen2.5-3b-q4km_metal_b12138.json").read_text(encoding="utf-8"))
    code, aggregate = replay(archive)
    if code != 1 or aggregate["summary"]["probes_verified"] != 20 or aggregate["summary"]["probes_diverged"] != 3:
        sys.exit("The replay differs from the archived result.")
    if sys.stdout.isatty() and not args.json:
        show(archive, aggregate["summary"])
        return
    print(json.dumps({"source": "offline_replay", "aggregate_exit_code": code, "report": aggregate}, indent=2))


if __name__ == "__main__":
    main()
