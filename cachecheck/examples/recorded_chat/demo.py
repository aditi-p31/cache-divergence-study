"""Make a synthetic chat workload and exercise four CI outcomes without a server."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from xml.etree import ElementTree

TOOL = Path(__file__).resolve().with_name("recorded_chat.py")
RUNS = ("A1", "B1", "B2", "A2")
ITEMS = [
    ("invoice", "The freight fee was charged twice. Which team should help?", "BILLING"),
    ("delivery", "Where is the truck? Which team should help?", "DISPATCH"),
    ("invoice-fr", "Le même montant apparaît deux fois sur la facture. Quelle équipe contacter ?", "BILLING"),
]


def save(path, items):
    with path.open("x", encoding="utf-8", newline="\n") as fp:
        for item in items:
            fp.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def fake_chat_rows(cases, build, error_index):
    """Your harness supplies the actual request, raw response and original grade."""
    for i, case in enumerate(cases):
        for run in RUNS:
            warm = run.startswith("A")
            body = dict(case["request"], cache_prompt=warm)
            correct = ITEMS[i][2]
            content = correct
            if i == error_index and warm:
                content = "BILLING" if correct == "DISPATCH" else "DISPATCH"
            response = {"id": f"sim-{build}-{i}-{run}", "model": body["model"],
                        "system_fingerprint": f"sim-{build}",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 40, "completion_tokens": 2, "total_tokens": 42,
                                  "prompt_tokens_details": {"cached_tokens": 39 if warm else 0}}}
            if build == "incomplete" and i == 0 and run == "B1":
                del response["usage"]["prompt_tokens_details"]["cached_tokens"]
            if build == "invalid" and i == 1 and run == "B2":
                response["model"] = "different-service"
            yield {"id": case["id"], "run": run, "request": body, "response": response,
                   "correct": content == correct}


def create(folder):
    cases = []
    for key, question, _ in ITEMS:
        messages = [{"role": "system", "content": "Route each ticket to BILLING or DISPATCH. Return the code only."},
                    {"role": "user", "content": question}]
        cases.append({"id": key, "question": question, "request": {
            "messages": messages, "model": "example-router", "temperature": 0, "seed": 42,
            "max_tokens": 8, "stream": False}})
    save(folder / "cases.jsonl", cases)
    digest = hashlib.sha256((folder / "cases.jsonl").read_bytes()).hexdigest()
    with (folder / "cases.sha256").open("x", encoding="ascii") as fp:
        fp.write(digest + "\n")
    for build in ("baseline", "clean", "regression", "invalid", "incomplete"):
        save(folder / (build + ".jsonl"), fake_chat_rows(cases, build, int(build == "regression")))
    return digest


def verify(folder):
    digest = create(folder)
    outputs = {}
    for code, build in enumerate(("clean", "regression", "invalid", "incomplete")):
        xml = folder / (build + ".xml")
        p = subprocess.run([sys.executable, "-IB", str(TOOL), "compare", "cases.jsonl",
                            "baseline.jsonl", build + ".jsonl", "--expected", "3",
                            "--cases-sha256", digest, "--min-correct", "2", "--junit", str(xml)],
                           cwd=folder, capture_output=True, timeout=30)
        data = json.loads(p.stdout)
        suite = ElementTree.parse(xml).getroot()
        if p.stderr or p.returncode != code or data["exit_code"] != code or (
                suite.get("failures"), suite.get("errors")) != (str(int(code == 1)), str(int(code > 1))):
            raise ValueError("unexpected result")
        if code == 1:
            c = data["counts"]
            if not (c["baseline_warm_correct"] == c["candidate_warm_correct"] == 2 and
                    c["warm_losses"] == c["warm_gains"] == 1):
                raise ValueError("expected a hidden regression")
        outputs[build] = {"exit": code, "status": data["status"]}
    print(json.dumps({"synthetic": True, "self_test": "passed", "examples": outputs}, indent=2))


def run(keep=None):
    try:
        if keep is not None:
            keep.mkdir(mode=0o700)
            verify(keep.resolve())
        else:
            with tempfile.TemporaryDirectory() as tmp:
                verify(Path(tmp).resolve())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, ElementTree.ParseError):
        print(json.dumps({"synthetic": True, "self_test": "failed", "exit_code": 2,
                          "reasons": ["cannot_complete_demo"]}))
        return 2
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", type=Path, help="new directory for synthetic files and reports")
    raise SystemExit(run(parser.parse_args().keep))
