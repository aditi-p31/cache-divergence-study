"""Run two synthetic requests on local llama.cpp b12138 and check scheduler logs.
Keep the entire output private. Logs include model paths and token-level prompts.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess


def require(condition, name):
    if not condition:
        raise ValueError(name)


def digest(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1048576), b""):
            result.update(chunk)
    return result.hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")


# The debug print includes the token's piece, which can itself be a newline.
# The harness accepts only the built-in English color prompts and fixed weights.
TOKEN = re.compile(r"^ubatch_print:\s+(\d+): id = +(\d+) \([^\)]*\), pos = +(\d+), "
                   r"n_seq_id = +1, seq_id = \[(0\.?|\.1)\], output = ([01])$", re.M)


def rows(block, logical_outputs=None):
    def field(key):
        value, = re.findall(r"^ubatch_print: +" + key + r" += +(\d+)$", block, re.M)
        return int(value)
    result = []
    for index, token, pos, mask, out in TOKEN.findall(block):
        require(int(index) == len(result), "ubatch row order")
        result.append((0 if mask.startswith("0") else 1, int(pos), int(token), int(out)))
    require(len(result) == field("n_tokens") > 0, "ubatch tokens")
    # This revision prints the allocator's output total even for split records.
    if logical_outputs is None:
        logical_outputs = sum(r[3] for r in result)
    require(logical_outputs == field("n_outputs"), "logical logits")
    sequence_ids = set(r[0] for r in result)
    require(len(sequence_ids) == field("n_seqs_unq"), "ubatch sequence count")
    ids, = re.findall(r"^ubatch_print: +seq_id_unq = \[([ 0-9]+)\]$", block, re.M)
    require(list(map(int, ids.split())) == sorted(sequence_ids), "ubatch sequence membership")
    return result


def splits(log, capacity):
    require("offloaded 0/25 layers to GPU" in log and "CPU KV buffer" in log, "CPU layer check")
    require(log.count("dev = CPU") >= 24 and "CPU compute buffer" in log, "CPU KV check")
    decoder = re.compile(r"^BEGIN_DECODE (\d+)\n(.*?)^END_DECODE \1$", re.M | re.S)
    decoded = []
    for number, body in decoder.findall(log):
        require(int(number) == len(decoded) + 1, "decode id")
        # Pinned revision prints the logical input once, followed by one marked
        # ubatch_add per internal scheduler split. Do not double-count the first.
        inp, *blocks = body.split("ubatch_add: added ubatch to split:\n")
        logical = rows(inp)
        parts = [rows(block, sum(r[3] for r in logical)) for block in blocks]
        require(parts and all(0 < len(p) <= capacity for p in parts), "ubatch capacity")
        require([r for part in parts for r in part] == logical, "reordered or missing split rows")
        decoded.append((logical, parts))
    require(len(decoded) == log.count("BEGIN_DECODE ") == log.count("END_DECODE "), "decode coverage")
    require(sum(len(parts) for _, parts in decoded) == log.count("ubatch_add: "), "split coverage")
    return decoded


def members(batch, ids):
    counts = Counter(r[0] for r in batch)
    return [dict(attempt_id=ids[i], tokens=n) for i, n in counts.items()]


def parse(trace, engine, settings, name, run_id, ids, planned):
    decoded = splits(engine, settings["n_ubatch"])
    inputs, started, done, events, timing = [], [], [], [], []
    generated = [[], []]
    evaluated = [[], []]
    seed = settings["prefix_tokens_per_sequence"]
    warmups = 0
    seen = 0
    previous_ns = -1
    pending = []
    lines = trace.splitlines()
    require(lines and lines.pop() == "done", "unfinished launch")

    def emit(t, kind, **fields):
        events.append(dict(seq=len(events)+1, t_ns=t, kind=kind, **fields))

    for line in lines:
        kind, key, *args = line.split()
        i = int(key)
        if kind == "input":
            require(not seen and not started and i == len(inputs) and args[0] == ids[i], "input order")
            inputs.append(list(map(int, args[1:])))
            require(planned is None or planned[i] == inputs[i], "prompt mismatch")
            continue
        require(len(inputs) == 2 and (not pending or kind == "sample"), "incomplete sequence")
        t = int(args[0])
        require(t > previous_ns, "nonmonotone clock")
        previous_ns = t
        if kind == "start":
            require(i == len(started) and int(args[1]) == len(evaluated[i]) == seed, "start position")
            started.append(i)
            emit(t, kind, attempt_id=ids[i], request_sha256=digest(inputs[i]),
                 prompt_tokens=len(inputs[i]), cached_tokens=seed)
        elif kind in ("seed", "batch"):
            logical, parts = decoded[seen]
            seen += 1
            require(i == seen and t < int(args[1]), "batch timing or order")
            previous_ns = int(args[1])
            submitted = [tuple(map(int, row.split(":"))) for row in args[2:]]
            require(submitted == logical, "native and scheduler token mismatch")
            if kind == "seed":
                require(seed and not started and not warmups, "unexpected seed")
                warmups += 1
            else:
                require(name == "shared" or len(set(r[0] for r in logical)) == 1, "shared singleton")
            for seq, pos, token, output in logical:
                require(pos == len(evaluated[seq]), "position gap")
                require(kind == "seed" or (seq in started and seq not in done), "inactive sequence")
                expected = inputs[seq] + generated[seq]
                require(pos < len(expected) and expected[pos] == token, "token chain")
                require(output == int(kind == "batch" and pos == len(expected)-1), "sampling position")
                evaluated[seq].append(token)
                if output:
                    pending.append(seq)
            if kind == "batch":
                require(len(pending) == (2 if name == "shared" else 1), "expected member count")
                emit(previous_ns, kind, members=members(logical, ids),
                     microbatches=[members(part, ids) for part in parts])
            timing.append(dict(call=seen, stage=kind, begin_ns=t, end_ns=previous_ns,
                               submitted_tokens=len(logical), split_count=len(parts)))
        elif kind == "sample":
            require(pending and i == pending.pop(0), "unexpected sampled sequence")
            generated[i].append(int(args[1]))
        elif kind == "finish":
            require(i == len(done) and i in started, "finish order")
            require(generated[i] == list(map(int, args[1:])), "finish token mismatch")
            require(len(generated[i]) == settings["output_limit"], "incomplete generation")
            require(evaluated[i] == inputs[i] + generated[i][:-1], "attempt token accounting")
            done.append(i)
            emit(t, kind, attempt_id=ids[i], output_sha256=digest(generated[i]))
        else:
            raise ValueError("unexpected trace record")
    require(len(inputs) == 2 and inputs[0] != inputs[1], "input count or uniqueness")
    if planned is None:
        require(not decoded and not events, "planned input contains inference")
        return inputs
    require(not pending and len(done) == 2 and seen == len(decoded) and warmups == int(bool(seed)),
            "incomplete capture")
    attempts = [dict(attempt_id=ids[i], request_sha256=digest(inputs[i]), output_sha256=digest(generated[i]),
                     status="ok", output_tokens=len(generated[i])) for i in (0, 1)]
    launch = dict(schema_version=1, settings_sha256=digest(settings), launch_id=run_id,
                  mode="serial" if name == "serial" else "concurrent", attempts=attempts, events=events)
    return launch, timing


def run(scheduler, model, folder, settings, reverse, label, kind, inputs=None):
    run_id = secrets.token_hex(16)
    ids = [secrets.token_hex(16) for _ in range(2)]
    cmd = [str(scheduler), str(model), kind, str(reverse), str(settings["prefix_tokens_per_sequence"]),
           str(settings["n_ubatch"]), *ids]
    env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR") if k in os.environ}
    env["LLAMA_BATCH_DEBUG"] = "1"
    stdout, stderr = (folder / "raw" / (label + ext) for ext in (".txt", ".log"))
    with stdout.open("xb") as out, stderr.open("xb") as err:
        subprocess.run(cmd, stdout=out, stderr=err, env=env, cwd=folder, timeout=90, check=True)
    engine, trace = stdout.read_text(encoding="utf-8").split("\n", 1)
    tag, library = engine.split(" ", 1)
    require(tag == "library" and Path(library).is_absolute(), "unresolved library")
    native_hash = file_hash(Path(library))
    if inputs is None:
        settings["libllama_sha256"] = native_hash
    require(settings["libllama_sha256"] == native_hash, "library changed")
    return parse(trace, stderr.read_text(encoding="utf-8"), settings, kind, run_id, ids, inputs)


def capture(args):
    os.umask(0o077)
    root = args.output.resolve()
    scheduler, model = args.scheduler.resolve(strict=True), args.model.resolve(strict=True)
    root.mkdir(mode=0o700)
    weights = file_hash(model)
    require(weights == "20693aeb02c63304e263a72453b6ab89e1c700a87c6948cac523ac1e6f7cade0", "wrong GGUF")
    settings = dict(expected_build="llama.cpp-f7b41cca4fecc8164c7ea45bfb55dfff7633842f", backend="CPU",
                    model_sha256=weights, scheduler_sha256=file_hash(scheduler), n_threads=2, n_ctx=1024,
                    n_batch=512, n_seq_max=2, kv_unified=True, sampling="greedy-first-max", output_limit=8)
    cases = [("cold", 0, 0, 512), ("reverse", 1, 0, 512), ("warm", 0, 16, 512),
             ("warm-reverse", 1, 16, 512), ("micro1", 0, 0, 1)]
    base = None
    for case, reverse, seed, capacity in cases:
        folder = root / case
        folder.mkdir()
        (folder / "micro").mkdir()
        (folder / "raw").mkdir()
        cfg = dict(settings, prefix_tokens_per_sequence=seed, n_ubatch=capacity)
        inputs = run(scheduler, model, folder, cfg, reverse, "plan", "plan")
        save(folder / "settings.json", cfg)
        if base is None:
            base = inputs
        require(inputs == (base[::-1] if reverse else base), "request ordering")
        requests = [dict(request_sha256=digest(ids), prompt_tokens=len(ids), cached_tokens=seed) for ids in inputs]
        save(folder / "plan.json", dict(schema_version=1, settings_sha256=digest(cfg), requests=requests))
        pin = file_hash(folder / "plan.json")
        (folder / "pin.txt").write_text(pin + "\n")
        for label, kind in [("serial1","serial"), ("shared1","shared"), ("shared2","shared"),
                            ("serial2","serial"), ("split","split")]:
            data, timing = run(scheduler, model, folder, cfg, reverse, label, kind, inputs)
            require(file_hash(folder/"plan.json") == pin and file_hash(scheduler) == cfg["scheduler_sha256"],
                    "input or scheduler changed")
            save(folder / "raw" / (label + "-timing.json"), timing)
            save(folder / "micro" / (label + ".json"), data)
            for event in data["events"]:
                event.pop("microbatches", None)
            save(folder / (label + ".json"), data)
            print(case, label, len(timing), "native calls verified", flush=True)
    require(file_hash(model) == weights, "model changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scheduler", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    capture(cli.parse_args())
