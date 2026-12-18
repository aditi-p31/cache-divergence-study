"""Run a private local preflight or a fixed Inspect/vLLM pilot. No cloud provisioning."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
PLAN = "a70cd04f1cda589d8109d9141101d3ea22e7d48cc0bcadb6a33be20b741b9461"
REV = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
MODEL = "Qwen/Qwen2.5-3B-Instruct"
PROMPTS = "4e65206f1761e8aedecf10672e30701b25153a22006a1df57cde388e0dbac388"
PASSES = ("A1", "B1", "B2", "A2")


class Stop(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise Stop(msg)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def command(arm, directory, test):
    task = "preflight.py" if test else "inspect_evals/gsm8k"
    count = "2" if test else "100"
    args = [PYTHON, "-B", str(ROOT / "telemetry/capture.py"), "--out",
            str(directory / "usage.jsonl"), "--expected", count, "--", "eval", task,
            "--model", "vllm/" + MODEL, "--limit", count, "--temperature", "0",
            "--seed", "42", "--max-tokens", "16" if test else "512",
            "--max-samples", "1", "--max-connections", "1", "--max-retries", "0",
            "--log-level", "debug", "--log-format", "json", "--display", "none",
            "--log-dir", str(directory / "logs")]
    if not test:
        args += ["-T", "fewshot=10", "-T", "fewshot_seed=42", "-T", "shuffle_fewshot=true"]
    for option in ("host=127.0.0.1", "configure_logging=true", "dtype=bfloat16", "generation_config=vllm",
                   "revision=" + REV, "tokenizer_revision=" + REV, "enable_prompt_tokens_details=true",
                   "enable_prefix_caching=false" if arm.startswith("A") else "no_enable_prefix_caching=true"):
        args.extend(["-M", option])
    return args


def environment():
    # Keep only runtime settings that do not select a different model, cache or endpoint.
    allowed = {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "VIRTUAL_ENV", "LD_LIBRARY_PATH",
               "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "CUDA_HOME", "HF_HOME",
               "XDG_CACHE_HOME", "XDG_DATA_HOME", "USER", "OMP_NUM_THREADS"}
    env = {k: v for k, v in os.environ.items() if k in allowed}
    # Preserve the venv link. Resolving it can point back to the system Python.
    env["PATH"] = str(Path(PYTHON).parent) + os.pathsep + env.get("PATH", os.defpath)
    env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", NO_PROXY="127.0.0.1,localhost,::1",
               no_proxy="127.0.0.1,localhost,::1", PYTHON_DOTENV_DISABLED="1")
    return env


def remaining(limit, maximum):
    available = limit - time.monotonic()
    require(available > 0, "Time budget exhausted")
    return min(available, maximum)


def hardware(env, deadline):
    code = """import torch, json
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit('Expected one visible NVIDIA GPU')
if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit('Native BF16 required')
p = torch.cuda.get_device_properties(0)
print(json.dumps(dict(name=p.name, memory=p.total_memory, cuda=torch.version.cuda,
                      capability=list(torch.cuda.get_device_capability(0)), uuid=str(getattr(p, "uuid", "not_reported")))))"""
    device = json.loads(subprocess.check_output([PYTHON, "-c", code], env=env, timeout=remaining(deadline, 120)))
    device["driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True, env=env, timeout=remaining(deadline, 30)).splitlines()[0]
    return device


def fingerprint(env, out, deadline, final=False):
    require(platform.system() == "Linux" and platform.machine() == "x86_64", "Linux x86_64 required")
    server = Path(PYTHON).parent / "vllm"
    require(server.is_file() and os.access(server, os.X_OK), "Install vllm in the active Python environment")
    require(bool(env.get("HF_HOME")), "Follow setup/README.md first")
    require(not (ROOT / ".env").exists(), "Remove .env overrides from the pilot directory")
    argv = [PYTHON, "-B", str(ROOT / "setup/check_inputs.py"), "--plan", str(ROOT / "paired.csv")]
    with (out / ("verification-end.log" if final else "verification.log")).open("xb") as err:
        manifest = json.loads(subprocess.check_output(argv, env=env, stderr=err, timeout=remaining(deadline, 900)))
    require(manifest["scope"] == "full_inputs" and manifest["plan_sha256"] == PLAN
            and manifest["model_revision"] == REV, "Unverified setup")
    files = ("pilot.py", "preflight.py", "paired.csv", "setup/requirements.txt", "setup/check_inputs.py",
             "setup/model-files.json", "telemetry/capture.py", "adapter/import_logs.py", "PROTOCOL.md")
    return {"hardware": hardware(env, deadline), "inputs": manifest, "python": platform.python_version(),
            "files": {name: digest(ROOT / name) for name in files}}


def execute(argv, path, env, remaining):
    require(remaining > 0, "Time budget exhausted")
    with path.open("xb") as log:
        proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            code = proc.wait(timeout=remaining)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass
            raise Stop("Timed out or interrupted. Check for residual GPU processes")
        require(code == 0, "Pass did not complete. Inspect the private console log")


def preflight_answer(sample, response):
    """Require a usable model reply without treating preflight as an accuracy test."""
    require(isinstance(response, dict) and response.get("model") == MODEL
            and not response.get("error") and not response.get("fallback"),
            "Wrong or failed preflight model")
    choices = response.get("choices")
    require(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict),
            "Expected one preflight choice")
    choice = choices[0]
    finish = choice.get("stop_reason")
    message = choice.get("message")
    require(finish in ("stop", "max_tokens") and isinstance(message, dict)
            and message.get("role") == "assistant" and message.get("model", MODEL) == MODEL
            and not any(message.get(k) for k in ("tool_calls", "function_call", "refusal", "error")),
            "Invalid preflight choice")
    answer = response.get("completion")
    content = message.get("content")
    # Inspect can store the event's message by reference while retaining the
    # completion as plain text. Check the actual text in both representations.
    if isinstance(content, str) and content.startswith(("attachment://", "tc://")):
        attachments = sample.get("attachments")
        require(isinstance(attachments, dict), "Missing preflight attachment")
        content = attachments.get(content.split("://", 1)[1])
    require(isinstance(answer, str) and answer.strip() and content == answer,
            "Missing or inconsistent preflight completion")
    return answer, finish


def verify_pass(folder, arm, test):
    launch = read(folder / "launch.json")
    flags = launch["flags"]
    require(launch["host"] == "127.0.0.1" and "--enable-prompt-tokens-details" in flags
            and "--enable-prefix-caching" not in flags
            and ("--no-enable-prefix-caching" in flags) == arm.startswith("B"), "Launch mismatch")
    data = read(folder / "inspect.json")
    usage = [json.loads(s) for s in (folder / "usage.jsonl").read_text().splitlines()]
    samples = data["samples"]
    expected = 2 if test else 100
    require(data["status"] == "success" and len(samples) == len(usage) == expected, "Incomplete pass")
    ids = {r["id"] for r in usage}
    require(len(ids) == expected and ids == {s["output"]["response_id"] for s in samples},
            "Unmatched HTTP and Inspect records")
    for row in usage:
        n, cached = row["prompt_tokens"], row["cached_tokens"]
        require(type(n) is int and type(cached) is int and n > 0 and 0 <= cached <= n,
                "Missing or invalid token counts")
    counts = [x["cached_tokens"] for x in usage]
    by_id = {s["output"]["response_id"]: s for s in samples}
    require(counts[0] == 0, "Fresh server already showed cache reuse")
    if test:
        require(isinstance(data.get("eval"), dict) and data["eval"].get("model") == "vllm/" + MODEL,
                "Wrong preflight model")
        for uid, row in zip((3, 7), usage):
            sample = by_id[row["id"]]
            require(sample["id"] == uid and not any(sample.get(k) for k in
                    ("error", "error_retries", "limit", "model_fallbacks")), "Wrong preflight sample")
            events = sample["events"]
            require(not any(x["event"] in ("error", "sample_limit", "interrupt") for x in events),
                    "Incomplete preflight sample")
            model, = (x for x in events if x["event"] == "model")
            require(not any(model.get(k) for k in ("retries", "cache", "error", "pending")) and
                    len(model.get("request_ids") or []) <= 1, "Retried or cached model call")
            require(model.get("model") == "vllm/" + MODEL and
                    preflight_answer(sample, sample["output"]) == preflight_answer(sample, model.get("output")),
                    "Conflicting preflight model or completion")
            for response in (sample["output"], model["output"]):
                tokens = response["usage"]
                cached, n = row["cached_tokens"], row["prompt_tokens"]
                reported = tokens.get("input_tokens_cache_read")
                require(response["response_id"] == row["id"] and not response.get("error")
                        and (reported is None or type(reported) is int and reported == cached)
                        and type(tokens["input_tokens"]) is int and not tokens.get("input_tokens_cache_write")
                        and tokens["input_tokens"] + cached == n
                        and response.get("input_context_tokens", n) == n, "Conflicting preflight counts")
    else:
        from adapter.import_logs import prompt
        ordered = []
        for response in usage:
            sample = by_id[response["id"]]
            model, = (x for x in sample["events"] if x["event"] == "model")
            ordered.append(prompt(sample, model)[0])
        require(hashlib.sha256("\n".join(ordered).encode("ascii")).hexdigest() == PROMPTS,
                "Prompt content, few-shot prefix or request order changed")
    if arm.startswith("B"):
        require(not any(counts), "Recomputation showed cache reuse")
    if test:
        require((counts[1] > 0) == arm.startswith("A"),
                "Non-study prefix did not yield the required hit and miss pattern")
    return {"requests": expected, "hits": sum(x > 0 for x in counts),
            "files": {name: digest(folder / name) for name in ("inspect.json", "usage.jsonl", "launch.json")}}


def run_pass(out, arm, test, env, deadline):
    folder = out / arm
    folder.mkdir(mode=0o700)
    argv = command(arm, folder, test)
    save(folder / "started.json", {"time": utc(), "command": argv})
    execute(argv, folder / "console.log", env, deadline - time.monotonic())
    logs = list((folder / "logs").glob("*.json"))
    require(len(logs) == 1, "Expected exactly one Inspect log")
    logs[0].rename(folder / "inspect.json")
    receipt = verify_pass(folder, arm, test)
    save(folder / "finished.json", {"time": utc(), **receipt})
    print(f"{arm} complete. {receipt['requests']} requests, {receipt['hits']} observed hits.", flush=True)
    return receipt


def score(out):
    from adapter.import_logs import convert
    from llm_cachecheck import evaluation
    csv_path = out / "private.csv"
    convert(out, ROOT / "paired.csv", csv_path)
    rows = list(evaluation.read_csv(csv_path))
    result = evaluation.analyze(rows, 100, 90, PLAN)
    # Local review index only. Fields contain no prompts or answers.
    review = []
    for row in rows:
        grades = {a: int(row[a + "_correct"]) for a in PASSES}
        if len(set(grades.values())) != 1:
            review.append(dict(position=int(row["position"]), grades=grades,
                               truncated=[a for a in PASSES if row[a + "_finish"] == "max_tokens"]))
    save(out / "review-private.json", review)
    save(out / "aggregate.json", result)
    print(result["status"], flush=True)
    return result["exit_code"]


def launch(opts):
    os.umask(0o077)
    test = opts.stage == "preflight"
    env = environment()
    out = opts.out.resolve()
    require(not out.exists(), "Choose a new output directory for each attempt")
    out.mkdir(mode=0o700, parents=True)
    deadline = time.monotonic() + opts.minutes * 60
    save(out / "attempt.json", {"stage": opts.stage, "started": utc(), "minutes": opts.minutes})
    fp = fingerprint(env, out, deadline)
    save(out / "environment.json", fp)
    if not test:
        previous = opts.preflight.resolve()
        require(read(previous / "environment.json") == fp, "Environment changed after preflight")
        proof = read(previous / "completed.json")
        require(proof["stage"] == "preflight" and proof["passes"] ==
                {a: verify_pass(previous / a, a, True) for a in ("A", "B")}, "Invalid preflight")
    passes = {}
    for arm in (("A", "B") if test else PASSES):
        require(hardware(env, deadline) == fp["hardware"], "GPU changed")
        passes[arm] = run_pass(out, arm, test, env, deadline)
    require(fingerprint(env, out, deadline, final=True) == fp, "Environment or input files changed")
    for arm, receipt in passes.items():
        require(verify_pass(out / arm, arm, test) == receipt, "Evidence changed")
    code = 0 if test else score(out)
    save(out / "completed.json", {"stage": opts.stage, "finished": utc(), "exit_code": code, "passes": passes})
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("preflight", "study"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, help="Completed non-study check, required for study")
    parser.add_argument("--minutes", type=int, required=True, help="Time budget for this stage on this host")
    args = parser.parse_args()
    if (args.stage == "study") != bool(args.preflight) or args.minutes <= 0:
        parser.error("Use a positive budget and supply --preflight only with study")
    try:
        return launch(args)
    except (Stop, ValueError, IndexError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        print(f"Inconclusive. {exc if isinstance(exc, Stop) else type(exc).__name__}. "
              "Keep this attempt private and inspect the logs.", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
