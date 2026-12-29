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


CHAT_TESTS = ("test_conversion.py", "test_recorded_chat_cli.py")


def chat_example(archive):
    """Require the checked-in example and its tests in the source distribution."""
    source = Path(__file__).resolve().parents[1] / "examples" / "recorded_chat"
    members = {m.name.partition("/")[2]: m for m in archive if m.isfile()}
    example = {}
    for name in ("README.md", "demo.py", "recorded_chat.py", *CHAT_TESTS):
        relative = "examples/recorded_chat/" + name
        if relative not in members:
            raise SystemExit(f"Source distribution is missing {relative}")
        with archive.extractfile(members[relative]) as stream:
            example[name] = stream.read()
        if example[name] != (source / name).read_bytes():
            raise SystemExit(f"Source distribution has a stale {relative}")
    return example


def check_answer_files(archive):
    """Keep the worked trial and its pinned JSONL bytes together in a source build."""
    source = Path(__file__).resolve().parents[1]
    members = {m.name.partition("/")[2]: m for m in archive if m.isfile()}
    for name in ("README.md", "COLLECT.md", "Decision-note.md", "check.py", "demo.py",
                 "verify_traces.py", "test_traces.py",
                 "test_job.py", "pair/README.md", "pair/check_pair.py", "pair/warm.json",
                 "pair/cold.json", "example/settings.json", "example/plan.jsonl",
                 "example/baseline.jsonl", "example/candidate.jsonl"):
        path = "examples/answer_key/" + name
        if path not in members:
            raise SystemExit(f"Source distribution is missing {path}")
        with archive.extractfile(members[path]) as stream:
            if stream.read() != (source / path).read_bytes():
                raise SystemExit(f"Source distribution has a stale {path}")


def check_trial_files(archive):
    """The offline guides, plans, collectors and tests must ship together."""
    source = Path(__file__).resolve().parents[1]
    members = {m.name.partition("/")[2]: m for m in archive if m.isfile()}
    for path in ("INSPECT.md", "check.py", "inspect_compare.py", "inspect_session.py", "test_check.py",
                 "test_inspect_logs.py", "STABILITY.md", "CONTROLS.md", "REPLAY.md", "REPEAT.md", "repeat.py", "fresh_server.py",
                 "test_repeat.py", "stability.py",
                 "controls.py", "serial_trial.py", "replay.py", "serial_collect.py",
                 "DOCTOR.md", "STUDY.md", "EVALUATION.md", "doctor.py", "study.py", "test_serial_collect.py",
                 "reference/DOCTOR.md", "reference/STUDY.md", "reference/EVALUATION.md",
                 "reference/STABILITY.md", "reference/CONTROLS.md",
                 "test_doctor.py", "test_study.py", "test_trace_import.py", "test_long_replay.py",
                 "test_trim_replay.py", "test_study_coverage.py", "reference/INSPECT_IMPORT.md",
                 "concurrency.py", "CONCURRENCY.md", "test_concurrency.py",
                 "examples/concurrency/README.md", "examples/concurrency/capture.py",
                 "examples/concurrency/scheduler.cpp",
                 "inspect_reader.py", "inspect_export.py", "test_inspect_export.py",
                 "examples/inspect/check_inspect.py", "examples/inspect/ROUTING.md",
                 "examples/inspect-routing.zip",
                 "examples/stability/plan.json", "examples/stability/observations.jsonl",
                 "examples/controls/plan.json", "examples/controls/observations.jsonl",
                 "examples/session_replay/plan.json", "examples/session_replay/tool-plan.json",
                 "examples/serial_trial/README.md", "examples/serial_trial/VLLM_011.md",
                 "examples/serial_trial/job.json",
                 "examples/serial_trial/observed.jsonl",
                 "examples/serial_trial/collect.py", "examples/serial_trial/test_collect.py"):
        if path not in members:
            raise SystemExit(f"Source distribution is missing {path}")
        with archive.extractfile(members[path]) as stream:
            if stream.read() != (source / path).read_bytes():
                raise SystemExit(f"Source distribution has a stale {path}")


def check_workflows(run, examples, version):
    for suffix in ("doctor", "study", "serial", "replay", "concurrency"):
        name = "llm-cachecheck-" + suffix
        if run(name, "--version") != version or not run(name, "--help"):
            raise SystemExit(f"Unexpected version or missing help for {name}")
        demo = json.loads(run(name, "demo"))
        if json.loads(run("llm-cachecheck", suffix, "demo")) != demo:
            raise SystemExit(f"Installed alias for {name} differs from its command")
        if suffix == "doctor" and demo["report"]["cached_tokens"] != [0, 16, 0]:
            raise SystemExit("Missing verified telemetry in doctor demo")
        if suffix == "concurrency" and demo["report"]["changed_requests"] != 1:
            raise SystemExit("Missing shared batch comparison")
        if suffix == "study":
            m = demo["report"]["sites"]["left"]["metrics"]
            if [m[x]["disagreements"] for x in ("ranking", "winner", "top_k")] != [3, 0, 3]:
                raise SystemExit("Installed study demo missed a changed shortlist")
        print("  OK", name, "and installed alias")
    if "--require-matched-cache-counts" not in run("llm-cachecheck", "study", "compare", "--help"):
        raise SystemExit("Missing strict cache count comparison")
    pin = run("python", "-IB", "-c", """
import hashlib, json, pathlib, sys
data = json.loads(sys.argv[1])
for i, launch in enumerate(data["launches"]):
    pathlib.Path(f"launch-{i}.json").write_text(json.dumps(launch), encoding="utf-8")
raw = json.dumps(data["plan"]).encode()
pathlib.Path("schedule.json").write_bytes(raw)
print(hashlib.sha256(raw).hexdigest())
""", run("llm-cachecheck", "concurrency", "demo", "--example"))
    run("llm-cachecheck", "concurrency", "validate", "schedule.json", "--plan-sha256", pin)
    grouped = json.loads(run("llm-cachecheck-concurrency", "check", "schedule.json",
                             *[f"launch-{i}.json" for i in range(4)],
                             "--plan-sha256", pin, "--require-shared-microbatches",
                             "--require-shared-decode", expected=1))
    if grouped["changed_requests"] != 1 or grouped["launches"][1]["shared_microbatches"] != 2:
        raise SystemExit("Unexpected concurrency decision")
    for task in ("prices", "routing", "search"):
        run("llm-cachecheck", "serial", "init", task, "--example", task)
        job = str(Path(task) / "job.json")
        plan = str(Path(task) / "plan.json")
        key = str(Path(task) / "answers.json")
        prepared = json.loads(run("llm-cachecheck-serial", "prepare", job, plan, "--answers", key))
        if len(prepared["answers_sha256"]) != 64:
            raise SystemExit("Missing validated key digest")
        pin = prepared["plan_sha256"]
        run("llm-cachecheck", "serial", "validate", plan, "--plan-sha256", pin)
        verified = json.loads(run("llm-cachecheck", "serial", "validate", plan, "--plan-sha256", pin, "--job", job))
        if verified["job_verified"] is not True:
            raise SystemExit("Collector did not verify original job")
        run("llm-cachecheck", "serial", "validate", plan, "--plan-sha256", "0" * 64, expected=2)
        run("llm-cachecheck", "serial", "prepare", job, plan, expected=2)
    run("python", "-IB", "-c", """
import sys, json
with open(sys.argv[1], encoding="utf-8") as source:
    data = json.load(source)
with open("agent.jsonl", "x", encoding="utf-8") as out:
    for n, body in enumerate(data["requests"], 1):
        reply = dict(id=str(n), model=body["model"], choices=[data["baseline"][n-1]])
        print(json.dumps(dict(position=n, session_id="test", request=body, response=reply)), file=out)
""", str(examples / "session_replay" / "tool-plan.json"))
    run("llm-cachecheck", "replay", "import", "agent.jsonl", "--expected", "2", "--target", "2",
        "--out", "agent.json")
    run("llm-cachecheck-replay", "validate", "agent.json", "--history", "append-only")
    run("llm-cachecheck", "replay", "import", "agent.jsonl", "--expected", "2", "--target", "2",
        "--compact", "--out", "compact.json")
    run("llm-cachecheck-replay", "validate", "compact.json", "--history", "append-only")
    if run("llm-cachecheck-inspect", "--version") != version or not run("llm-cachecheck", "inspect", "--help"):
        raise SystemExit("Missing Inspect entry point")
    run("python", "-IB", "-c", "from pathlib import Path; Path('log.json').write_bytes(b'{}')")
    for command in (["llm-cachecheck", "inspect"], ["llm-cachecheck-inspect"]):
        missing = json.loads(run(*command, "import", "log.json", "--sample-id", "1", "--epoch", "1",
                                 "--expected", "2", "--target", "2", expected=2))
        if missing.get("reason") != "inspect_not_installed":
            raise SystemExit("Inspect dependency must be optional")
    print("  OK installed compact plans and optional Inspect import")
    print("  OK installed trial starters, plan binding and replay import")


def check_trials(run):
    examples = Path(__file__).resolve().parents[1] / "examples"
    version = run("llm-cachecheck", "--version")
    check_workflows(run, examples, version)
    for suffix in ("stability", "controls", "serial", "replay"):
        name = "llm-cachecheck-" + suffix
        if run(name, "--version") != version or not run(name, "--help"):
            raise SystemExit(f"Unexpected version or missing help for {name}")
        if suffix == "serial":
            folder = examples / "serial_trial"
            measured = json.loads(run(name, "demo"))
            if measured["requests"] != 64 or measured["source"] != "recorded_local_model_on_synthetic_prompts":
                raise SystemExit("Missing serial trial measurements")
            run("python", "-IB", str(folder / "test_collect.py"))
            run("python", "-IB", str(folder / "collect.py"), "prepare",
                str(folder / "job.json"), "frozen.json")
            if json.loads(run(name, "validate", "frozen.json"))["status"] != "valid_plan":
                raise SystemExit("Serial plan validation failed")
            run(name, "check", "frozen.json", "absent-on", "absent-off", expected=2)
        else:
            demo = json.loads(run(name, "demo"))
            if demo["source"] != "synthetic" or demo["report"]["exit_code"] != 1:
                raise SystemExit(f"{name} missed the synthetic difference")
            if suffix == "replay":
                for plan in ("plan.json", "tool-plan.json"):
                    run(name, "validate", str(examples / "session_replay" / plan))
            else:
                folder = examples / suffix
                example = json.loads(run(name, "check", str(folder / "plan.json"),
                                         str(folder / "observations.jsonl"), expected=1))
                if example != demo["report"]:
                    raise SystemExit(f"{name} fixture differs from the offline demo")
        print("  OK", name, "installed example")


def check_install(artifact, example):
    print("Checking", artifact.name, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Match python -m venv. Some POSIX interpreters locate libpython
        # relative to their executable and cannot run as a detached copy.
        venv.create(root / "env", with_pip=True, symlinks=os.name == "posix")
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
        for suffix in ("", "-eval", "-compare", "-scores", "-collect", "-demo", "-score-gate", "-chat"):
            name = "llm-cachecheck" + suffix
            args = [] if suffix == "-demo" else ["--help"]
            if not run(name, *args):
                raise SystemExit(f"{name} produced no output")
            print("  OK", name, *args)
        menu = run("llm-cachecheck", "help")
        commands = run("python", "-I", "-c",
                       "import importlib.metadata as m; "
                       "print(' '.join(e.name[15:] for e in m.distribution('llm-cachecheck').entry_points "
                       "if e.group == 'console_scripts' and e.name.startswith('llm-cachecheck-')))")
        for command in ["check", *commands.split()]:
            if not any(line.split()[:2] == ["llm-cachecheck", command] for line in menu.splitlines()):
                raise SystemExit(f"Missing {command} in command menu")
            if not run("llm-cachecheck", command, "--help"):
                raise SystemExit(f"No help for {command}")
        if run("llm-cachecheck", "demo", "--json") != run("llm-cachecheck-demo", "--json"):
            raise SystemExit("The two offline demo commands disagree")
        print("  OK command menu and installed command aliases")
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
        chat = json.loads(run("llm-cachecheck-chat", "demo"))
        codes = {key: value["exit"] for key, value in chat["examples"].items()}
        if (chat["synthetic"] is not True or chat["self_test"] != "passed"
                or codes != {"clean": 0, "regression": 1, "invalid": 2, "incomplete": 3}):
            raise SystemExit("Installed chat demo missed a decision")
        print("  OK llm-cachecheck-chat demo")
        check_trials(run)

        # Top-level unittest discovery skips the nested example. Check its
        # shipped scripts in isolation against each freshly installed package.
        for name, data in example.items():
            (root / name).write_bytes(data)
        run("python", "-IB", "-c",
            "from pathlib import Path; from llm_cachecheck import recorded_chat, chat_demo; "
            "assert Path(recorded_chat.__file__).read_bytes() == Path('recorded_chat.py').read_bytes(); "
            "assert Path(chat_demo.__file__).read_bytes() == Path('demo.py').read_bytes()")
        for test in CHAT_TESTS:
            run("python", "-IB", test)
            print("  OK", test)
        trial = Path(__file__).resolve().parents[1] / "examples" / "answer_key"
        run("python", "-ISB", str(trial / "demo.py"))
        run("python", "-IB", str(trial / "test_job.py"))
        run("python", "-ISB", str(trial / "test_traces.py"))
        print("  OK exact-answer demo and installed job")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    dist = parser.parse_args().dist.resolve()
    sources, wheels = list(dist.glob("*.tar.gz")), list(dist.glob("*.whl"))
    if len(sources) != 1 or len(wheels) != 1:
        raise SystemExit("Expected exactly one sdist and one wheel in the build directory")
    with tarfile.open(sources[0]) as archive:
        files = {name.partition("/")[2] for name in archive.getnames()}
        example = chat_example(archive)
        check_answer_files(archive)
        check_trial_files(archive)
    missing = {p.name for p in Path(__file__).resolve().parents[1].glob("test*.py")} - files
    if missing:
        raise SystemExit(f"Tests missing from the source distribution: {sorted(missing)}")
    for artifact in sources + wheels:
        check_install(artifact, example)


if __name__ == "__main__":
    main()
