"""Smoke-test both local distributions. Run after python -m build cachecheck --outdir dist."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import venv


# Generate inputs with the installed package, outside the source checkout.
SCORE_FIXTURE = """\
import hashlib
import sys
from llm_cachecheck import evaluation

before = list(sys.path)
from llm_cachecheck import score_gate
assert score_gate.ev is evaluation and sys.path == before

question = "a" * 64
for path in ("baseline.csv", "candidate.csv"):
    runs = {}
    for run in evaluation.RUNS:
        warm = run.startswith("A")
        lost = warm and path == "candidate.csv"
        runs[run] = evaluation.observation(
            "b" * 64, 100, 90 if warm else 0, ("c" if lost else "d") * 64,
            "stop", not lost)
    evaluation.write_csv(path, [evaluation.paired_row(1, question, runs)])
print(hashlib.sha256(question.encode("ascii")).hexdigest())
"""


def check_install(artifact):
    print("Checking", artifact.name, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        venv.create(root / "env", with_pip=True)
        bin_dir = root / "env" / ("Scripts" if os.name == "nt" else "bin")
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env["PYTHONNOUSERSITE"] = "1"

        def run(program, *args, expected=0):
            executable = bin_dir / (program + (".exe" if os.name == "nt" else ""))
            if not executable.is_file():
                raise SystemExit(f"{artifact.name} did not install {program}")
            result = subprocess.run([str(executable), *args], cwd=root, env=env,
                                    stdout=subprocess.PIPE, text=True)
            if result.returncode != expected:
                raise SystemExit(f"{program} exited {result.returncode}, expected {expected}\n{result.stdout}")
            return result.stdout.strip()

        # Force an actual source build for the sdist, never reuse a cached wheel.
        run("python", "-I", "-m", "pip", "install", "--disable-pip-version-check",
            "--no-cache-dir", "--no-deps", str(artifact))
        run("python", "-I", "-m", "pip", "check")
        run("python", "-I", "-c",
            "import llm_cachecheck as c, importlib.metadata as m; "
            "assert m.version('llm-cachecheck') == c.__version__")
        for suffix in ("", "-eval", "-compare", "-scores", "-collect", "-demo", "-score-gate"):
            name = "llm-cachecheck" + suffix
            args = [] if suffix == "-demo" else ["--help"]
            if not run(name, *args):
                raise SystemExit(f"{name} produced no output")
            print("  OK", name, *args)
        demo = json.loads(run("llm-cachecheck-demo", "--score-gate"))
        if demo["source"] != "synthetic_score_gate" or demo["report"]["exit_code"] != 1:
            raise SystemExit("Synthetic policy example failed")
        print("  OK llm-cachecheck-demo --score-gate")
        plan = run("python", "-I", "-c", SCORE_FIXTURE)
        report = json.loads(run("llm-cachecheck-score-gate", "baseline.csv", "candidate.csv",
                                "--expected", "1", "--plan-sha256", plan, "--min-correct", "1",
                                expected=1))
        if (report["status"] != "review_required" or report["counts"]["warm_losses"] != 1
                or report["reasons"] != ["candidate_warm_below_min_correct"]):
            raise SystemExit("Installed score gate missed a regression")
        print("  OK llm-cachecheck-score-gate detected a lost warm answer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    dist = parser.parse_args().dist.resolve()
    sources, wheels = list(dist.glob("*.tar.gz")), list(dist.glob("*.whl"))
    if len(sources) != 1 or len(wheels) != 1:
        raise SystemExit("Expected exactly one sdist and one wheel in the build directory")
    with tarfile.open(sources[0]) as archive:
        files = {name.partition("/")[2] for name in archive.getnames()}
    missing = {p.name for p in Path(__file__).resolve().parents[1].glob("test*.py")} - files
    if missing:
        raise SystemExit(f"Tests missing from the source distribution: {sorted(missing)}")
    for artifact in sources + wheels:
        check_install(artifact)


if __name__ == "__main__":
    main()
