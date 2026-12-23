#!/usr/bin/env python3
"""Run the CacheCheck action on this computer, the way a runner starts it.

  python3 run_action_locally.py mode=offline provider=anthropic responses=FOLDER
  python3 run_action_locally.py --stand-in differs mode=hosted provider=anthropic model=made-up

Reads the inputs and the env map of action.yml, starts the driver with only these
variables and the variables of your shell, and prints the outputs and the job summary.
It does not test GitHub's own part: the expressions, the masking of secrets and the
download of the action. An input that action.yml does not have is refused.

--stand-in KIND answers mode hosted or local from a made-up server in this process, with
a made-up key. No provider is called. KIND is one of the kinds of test_hosted.py,
test_second_test.py or test_local_servers.py, for example same or differs. Without
--stand-in the mode hosted sends paid calls with your key.

Standard library only. Run it from a copy of the repository.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import threading

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
ACTION = os.path.join(ROOT, "action")


def read_action():
    """(defaults of the inputs, required inputs, env map, outputs) of action.yml."""
    with open(os.path.join(ACTION, "action.yml"), encoding="utf-8") as fh:
        text = fh.read()
    inputs = text[text.index("\ninputs:"):text.index("\noutputs:")]
    outputs = text[text.index("\noutputs:"):text.index("\nruns:")]
    names = re.findall(r"^  ([a-z-]+):$", inputs, re.M)
    blocks = dict(zip(names, re.split(r"^  [a-z-]+:$", inputs, flags=re.M)[1:]))
    defaults = {n: (re.findall(r"^    default: (.*)$", b, re.M) or [""])[0].strip('"')
                for n, b in blocks.items()}
    required = [n for n, b in blocks.items() if "required: true" in b]
    env = dict(re.findall(r"^        ([A-Z_]+): \$\{\{ inputs\.([a-z-]+) \}\}$", text, re.M))
    return defaults, required, env, re.findall(r"^  ([a-z-]+):$", outputs, re.M)


def run(given, env=None):
    """Returns (exit code, log, outputs, job summary) of the driver for these inputs."""
    defaults, required, mapping, outputs = read_action()
    unknown = set(given) - set(defaults)
    if unknown or set(required) - set(given):
        raise ValueError("inputs that action.yml does not have, or that are missing: %s"
                         % ", ".join(sorted(unknown | (set(required) - set(given)))))
    values = dict(defaults, **given)
    env = dict(os.environ if env is None else env)
    env.update({name: values[key] for name, key in mapping.items()})
    with tempfile.TemporaryDirectory() as folder:
        files = {n: os.path.join(folder, n) for n in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY")}
        for path in files.values():
            open(path, "w").close()
        env.update(files, GITHUB_ACTION_PATH=ACTION)
        env.setdefault("RUNNER_TEMP", tempfile.gettempdir())
        done = subprocess.run([sys.executable, "-B", os.path.join(ACTION, "run.py")], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        texts = []
        for name in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
            with open(files[name], encoding="utf-8") as fh:
                texts.append(fh.read())
    found = dict(line.split("=", 1) for line in texts[0].splitlines())
    if set(found) - set(outputs):
        raise ValueError("the driver wrote an output that action.yml does not have")
    return done.returncode, done.stdout.decode("utf-8"), found, texts[1]


def stand_in(kind, given):
    """A server for this mode, and the inputs and variables that lead to it."""
    sys.path.insert(0, ROOT)
    if given.get("mode") == "local" and given.get("runtime", "ollama") != "ollama":
        import test_local_servers as made_up
        names = {"ollama-openai": "ollama", "openai-compatible": given.get("unload-call", "plain")}
        shape = names.get(given["runtime"], given["runtime"])
        if shape == "ollama":
            return made_up.ollama(kind), {"model": made_up.test_local_runtime.TAG}, {}
        return made_up.StandIn(shape, kind), {"model": made_up.MODEL}, {}
    if given.get("mode") == "local":
        import test_second_test as made_up
        server = made_up.FakeOllama(kind)
        return server, {"model": made_up.test_local_runtime.TAG}, {}
    import test_hosted as made_up
    server = made_up.StandIn(given["provider"], kind)
    return server, {"key-env": "STAND_IN_KEY", "args": given.get("args", "") + " --pause 0"}, {
        "STAND_IN_KEY": "not-a-real-key"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--stand-in", metavar="KIND")
    ap.add_argument("inputs", nargs="+", metavar="NAME=VALUE")
    args = ap.parse_args(argv)
    if not all("=" in item for item in args.inputs):
        ap.error("every input needs the form NAME=VALUE")
    given, env = dict(item.split("=", 1) for item in args.inputs), dict(os.environ)
    server = None
    if args.stand_in:
        server, more, variables = stand_in(args.stand_in, given)
        given.update(more, **{"base-url": server.url})
        env.update(variables)
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        code, log, outputs, summary = run(given, env)
    except ValueError as exc:
        ap.error(str(exc))
    finally:
        if server:
            server.shutdown()
            server.server_close()
    print(log)
    print("---- outputs")
    for item in outputs.items():
        print("%s=%s" % item)
    print("---- job summary")
    print(summary)
    print("---- the step exits %d" % code)
    return code


if __name__ == "__main__":
    sys.exit(main())
