"""Run the ten-case comparison with bundled, invented replies only."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
WHEEL = "llm_cachecheck-0.5.1-py3-none-any.whl"
DIGEST = "509a5850b52391ab460153ab79288a4cd2502c817e8a62b0217769dd77ecfb90"


def demo_package(work):
    """Use the offline kit's verified wheel or stage the same four checkout files."""
    package = work / "llm_cachecheck"
    package.mkdir()
    modules = [
        ("cachecheck.py", "__init__.py"),
        ("evaluation.py", "evaluation.py"),
        ("examples/score_gate.py", "score_gate.py"),
        ("examples/recorded_chat/recorded_chat.py", "recorded_chat.py"),
    ]
    wheel = HERE / WHEEL
    if wheel.is_file():
        payload = wheel.read_bytes()
        if sha256(payload).hexdigest() != DIGEST:
            raise ValueError("unexpected wheel")
        with ZipFile(BytesIO(payload)) as archive:
            for _, target in modules:
                (package / target).write_bytes(archive.read("llm_cachecheck/" + target))
    else:
        source = HERE.parents[1]
        for path, target in modules:
            shutil.copyfile(source / path, package / target)
    return work


def example(work):
    sys.path.insert(0, str(demo_package(work)))
    try:
        folder = HERE / "example"
        data = [str(folder / name) for name in (
            "settings.json", "plan.jsonl", "baseline.jsonl", "candidate.jsonl")]
        report = work / "trial.xml"
        pair = runpy.run_path(str(HERE / "pair" / "check_pair.py"))["check"]
        warm, cold = [str(HERE / "pair" / name) for name in ("warm.json", "cold.json")]
        if pair([warm, cold])[0] != 0 or pair([cold, warm])[0] != 3:
            return False
        job = runpy.run_path(str(HERE / "check.py"))
        with redirect_stdout(StringIO()) as out:
            try:
                rc = job["run"](["--locate", *data, str(report)])
            except job["BadInput"]:
                return False
        if rc != 1:
            return False
        result = json.loads(out.getvalue())
        counts, lines = result["counts"], result["private_plan_lines"]
        return (result["status"] == "review_required" and result["exit_code"] == 1
                and result["reported_fingerprints_pinned"] is True
                and counts["baseline_warm_correct"] == counts["candidate_warm_correct"] == 9
                and counts["baseline_cold_correct"] == counts["candidate_cold_correct"] == 10
                and counts["questions_to_review"] == 1
                and lines == {"warm_losses": [3], "warm_gains": [7], "new_splits": [3],
                              "cold_gains": [], "cold_losses": []}
                and ElementTree.parse(report).getroot().get("failures") == "1")
    finally:
        sys.path.pop(0)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        print("This self-test takes no arguments. See README.md for private runs.", file=sys.stderr)
        sys.exit(2)
    os.umask(0o077)
    try:
        with TemporaryDirectory() as directory:
            ok = example(Path(directory))
    except (OSError, ImportError, ValueError, KeyError, TypeError, ElementTree.ParseError):
        ok = False
    if not ok:
        print("Self-test failed. Check the original files and package version.", file=sys.stderr)
        sys.exit(2)
    from llm_cachecheck import __version__
    print(f"CacheCheck {__version__} | Synthetic catalog | Self-test passed")
    print("Warm 9/10 -> 9/10. Cold 10/10 -> 10/10.")
    print("Review the update. The brush lookup broke (line 3) and the hinge lookup recovered (line 7).")
    print("The comparison returned 1. This self-test returns 0 because it reproduced that result.")
    print("For score-only review, see check.py. To rehearse both trace checks, run rehearse.py.")
    print("For a real service rollout, follow the trusted collector instructions in COLLECT.md.")
