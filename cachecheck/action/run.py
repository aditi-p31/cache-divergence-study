"""Driver of the CacheCheck action. Runs one command and passes its result to the job.

Reads the inputs from CACHECHECK_INPUT_* variables only. Writes the outputs, the job
summary and one annotation. The command itself gets --no-text, so no answer, no prompt
and no message of a server reaches the log. The key stays in its own variable, which
only the command reads.

Exit status: 1 for a divergence unless fail-on is never, 2 for inputs that make no
sense, else 0. A run without a verdict exits 0 with a warning and says inconclusive.
With fail-on divergence-or-no-verdict it exits 2.

Standard library only. Python 3.8 or newer.
"""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import uuid

FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOSTED, LOCAL = "hosted.py", "local_runtime.py"
# mode: (script, options that the command always gets, needed inputs, other inputs)
MODES = {
    "hosted": (HOSTED, ["--yes"], ("provider", "model"),
               ("base-url", "key-env", "isolation-field", "probes", "n", "repeats", "confirm",
                "max-calls", "max-output-tokens")),
    "offline": (HOSTED, [], ("provider", "responses"),
                ("model", "isolation-field", "repeats", "confirm")),
    "local": (LOCAL, [], ("model",), ("runtime", "base-url", "key-env", "unload-call", "probes",
                                      "n", "confirm", "preflight")),
}
OPTIONS = {"responses": "--from-responses"}         # all others have the name of their input
INPUTS = sorted({n for m in MODES.values() for n in m[2] + m[3]})
# true or false, and the options for each
SWITCHES = {"confirm": {"true": ["--confirm"], "false": ["--no-confirm"]},
            "preflight": {"true": [], "false": ["--no-preflight"]}}
STRICT = "divergence-or-no-verdict"
GATE_REPEATS = "3"          # the gate that reference/HOSTED.md recommends, with the second test
SCHEMAS = {HOSTED: "llm-cachecheck-hosted-report", LOCAL: "llm-cachecheck-local-report"}


class Wrong(Exception):
    """The inputs of the action make no sense."""


def given(name):
    return os.environ.get("CACHECHECK_INPUT_" + name.upper().replace("-", "_"), "").strip()


def command(files):
    """The command line for the inputs."""
    mode = given("mode")
    if mode not in MODES:
        raise Wrong("mode must be hosted, offline or local")
    if given("fail-on") not in ("divergence", STRICT, "never"):
        raise Wrong("fail-on must be divergence, %s or never" % STRICT)
    script, argv, needed, others = MODES[mode]
    missing = [n for n in needed if not given(n)]
    if missing:
        raise Wrong("mode %s needs the input %s" % (mode, " and ".join(missing)))
    unused = [n for n in INPUTS if given(n) and n not in needed + others]
    if unused:
        raise Wrong("mode %s does not use the input %s" % (mode, " or ".join(unused)))
    argv = list(argv)
    for name in needed + others:
        value = given(name)
        if name in SWITCHES:
            if value not in ("", "true", "false"):
                raise Wrong("%s must be true or false" % name)
            argv += SWITCHES[name].get(value, [])
            continue
        if name == "repeats" and mode == "hosted":
            value = value or GATE_REPEATS
        if value:
            argv.append("%s=%s" % (OPTIONS.get(name, "--" + name), value))
    try:
        argv += shlex.split(given("args"))
    except ValueError:
        raise Wrong("args has a quote that is not closed") from None
    # Last, so that args cannot move the files or turn the text on.
    return script, argv + ["--no-text"] + ["--%s=%s" % item for item in files.items()]


def run(script, argv):
    """Runs the command and copies its output to the log. Returns the exit code."""
    sys.stdout.flush()
    log = sys.stdout.buffer
    # The output can hold names from a file or a server. No line of it is a workflow command.
    token = uuid.uuid4().hex
    log.write(b"::stop-commands::%s\n" % token.encode("ascii"))
    log.flush()
    try:
        child = subprocess.Popen([sys.executable, "-B", os.path.join(FOLDER, script)] + argv,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT,
                                 # An input must never name a program to run. See reference/CI.md.
                                 env=dict(os.environ, PYTHONIOENCODING="utf-8",
                                          CACHECHECK_NO_COLD_COMMAND="1"))
        with child.stdout:
            for line in child.stdout:
                log.write(line)
                log.flush()
        return child.wait()
    finally:
        log.write(b"\n::%s::\n" % token.encode("ascii"))
        log.flush()


def read_report(path, script, code):
    """The report, if this run wrote it and it agrees with the exit code. Else None."""
    try:
        with open(path, encoding="utf-8") as fh:
            report = json.load(fh)
        good = (report["schema"] == SCHEMAS[script] and report["exit_code"] == code
                and {"divergence": 1, "no_difference_detected": 0, "inconclusive": 2}[
                    report["outcome"]] == code
                and all(type(report["summary"][k]) is int for k in (
                    "probes_planned", "probes_valid", "probes_diverged")))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return report if good else None


def append(variable, text):
    """Add to one of the files that the runner names."""
    if os.environ.get(variable):
        with open(os.environ[variable], "a", encoding="utf-8", newline="\n") as fh:
            fh.write(text)


def main():
    """Python exits 1 on an uncaught error. Here 1 means only a divergence."""
    try:
        return drive()
    except Exception as exc:
        # The text of the error can hold a value of an input. Name only its kind.
        print("::error title=CacheCheck::The action failed: %s. No verdict." % type(exc).__name__)
        append("GITHUB_OUTPUT", "outcome=inconclusive\nexit-code=2\n")
        return 2


def drive():
    folder = tempfile.mkdtemp(prefix="cachecheck-", dir=os.environ.get("RUNNER_TEMP") or None)
    files = {"out": os.path.join(folder, "cachecheck.json"),
             "markdown": os.path.join(folder, "cachecheck.md"),
             "junit": os.path.join(folder, "cachecheck-junit.xml")}
    try:
        script, argv = command(files)
    except Wrong as exc:
        append("GITHUB_OUTPUT", "outcome=inconclusive\nexit-code=2\n")
        append("GITHUB_STEP_SUMMARY", "# CacheCheck\n\n**Not run.** The inputs are wrong: %s.\n"
               % exc)
        print("::error title=CacheCheck::The inputs are wrong: %s." % exc)
        return 2
    code = run(script, argv)
    report = read_report(files["out"], script, code)
    outcome = report["outcome"] if report else "inconclusive"
    values = {"outcome": outcome, "exit-code": code if report else 2}
    if report:
        for name, key in (("probes", "planned"), ("valid", "valid"), ("differing", "diverged")):
            values[name] = report["summary"]["probes_" + key]
        values.update(report=files["out"], markdown=files["markdown"], junit=files["junit"])
    append("GITHUB_OUTPUT", "".join("%s=%s\n" % item for item in values.items()))

    text = ""
    if outcome == "inconclusive":
        text = "> **Warning: no verdict.** This is no finding and no pass.\n\n"
    if report:
        with open(files["markdown"], encoding="utf-8") as fh:
            text += fh.read()
    else:
        text = "# CacheCheck\n\n" + text + ("The command wrote no report. The log of this step "
                                            "says why.\n")
    append("GITHUB_STEP_SUMMARY", text + "\n")

    fail = outcome == "divergence" and given("fail-on") != "never"
    strict = outcome == "inconclusive" and given("fail-on") == STRICT
    if outcome == "divergence":
        print("::%s title=CacheCheck::%d of %d valid probes gave another answer with the cache. "
              "See the job summary." % ("error" if fail else "warning", values["differing"],
                                        values["valid"]))
    elif outcome == "inconclusive":
        print("::%s title=CacheCheck::No verdict (exit 2). This is no finding and no pass. "
              "See the job summary." % ("error" if strict else "warning"))
    return 1 if fail else 2 if strict else 0


if __name__ == "__main__":
    sys.exit(main())
