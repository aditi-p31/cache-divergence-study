"""Run one pinned Inspect evaluation and capture local vLLM usage before SDK parsing."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

MODEL = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
HOST = "127.0.0.1"
ARM_A = "enable_prefix_caching=false"
ARM_B = "no_enable_prefix_caching=true"
VALUES = {"--dtype": "bfloat16", "--generation-config": "vllm",
          "--revision": REVISION, "--tokenizer-revision": REVISION}


class CaptureError(RuntimeError):
    """A fault invalidated the entire pass."""


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise CaptureError("Ambiguous duplicate key in completion JSON")
    return obj


def extract(body):
    """Only these three fields ever reach the sidecar. Never supply a missing zero."""
    if not isinstance(body, dict):
        raise CaptureError("Expected a chat completion object")
    request_id = body.get("id")
    if not isinstance(request_id, str) or not re.fullmatch(r"chatcmpl-[A-Za-z0-9_-]{1,128}", request_id):
        raise CaptureError("Missing or malformed vLLM completion ID")
    usage = body.get("usage")
    if not isinstance(usage, dict):
        raise CaptureError("Missing usage")
    prompt = usage.get("prompt_tokens")
    if type(prompt) is not int or prompt <= 0:
        raise CaptureError("Invalid prompt_tokens")
    details = usage.get("prompt_tokens_details")
    if details is not None and not isinstance(details, dict):
        raise CaptureError("Invalid prompt_tokens_details")
    cached = (details or {}).get("cached_tokens")
    if cached is not None and (type(cached) is not int or not 0 <= cached <= prompt):
        raise CaptureError("Invalid cached_tokens")
    return {"id": request_id, "prompt_tokens": prompt, "cached_tokens": cached}


class Capture:
    """One pass, one server, only one generation in flight. Any fault is sticky."""

    def __init__(self, output, expected):
        self.output = output
        self.expected = expected
        self.seen = set()
        self.pending = None
        self.endpoint = None
        self.failure = None

    def reject(self, message):
        self.failure = self.failure or message
        raise CaptureError(self.failure)

    async def before(self, request):
        if self.failure:
            raise CaptureError(self.failure)
        url = request.url
        if (url.scheme != "http" or url.host not in {"localhost", "127.0.0.1", "::1"}
                or not url.port):
            self.reject("Expected managed loopback vLLM")
        endpoint = (url.host, url.port)
        if self.endpoint is None:
            self.endpoint = endpoint
        if endpoint != self.endpoint:
            self.reject("vLLM address changed")
        route = (request.method, url.path)
        if route in {("GET", "/v1/models"), ("POST", "/tokenize")}:
            return
        if route != ("POST", "/v1/chat/completions"):
            self.reject("Unexpected vLLM endpoint")
        if self.pending is not None or len(self.seen) >= self.expected:
            self.reject("Extra, concurrent or retried generation")
        if request.headers.get("x-stainless-retry-count") != "0":
            self.reject("SDK retry or missing attempt counter")
        try:
            body = json.loads(request.content)
        except (ValueError, TypeError, RuntimeError):
            self.reject("Expected a JSON generation request")
        if not isinstance(body, dict) or body.get("stream", False) is not False or body.get("n", 1) != 1:
            self.reject("Expected a single non-streamed generation")
        self.pending = request

    async def after(self, response):
        # HTTPX calls hooks before consuming the response. aread() retains
        # those same bytes for the OpenAI client and makes no new request.
        if response.status_code != 200:
            self.reject("Non-200 response from vLLM")
        if response.request.url.path in {"/v1/models", "/tokenize"}:
            return
        if self.pending is None or response.request is not self.pending:
            self.reject("Response without the corresponding request")
        if response.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            self.reject("Expected a non-streamed JSON response")
        try:
            row = extract(json.loads(await response.aread(), object_pairs_hook=unique_keys))
        except CaptureError as exc:
            self.reject(str(exc))
        except (ValueError, TypeError):
            self.reject("Invalid JSON completion")
        if row["id"] in self.seen:
            self.reject("Duplicate completion ID")
        self.output.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.output.flush()
        if row["cached_tokens"] is None:
            self.reject("Missing explicit cached_tokens")
        self.seen.add(row["id"])
        self.pending = None

    def attach(self, client):
        client.event_hooks["request"].append(self.before)
        client.event_hooks["response"].append(self.after)
        return client

    def complete(self):
        if self.failure or self.pending is not None or len(self.seen) != self.expected:
            raise CaptureError(self.failure or "Incomplete or missing vLLM telemetry")


@contextmanager
def sidecar(path, expected):
    """Only publish a finished file after a clean CLI exit and complete coverage."""
    partial = path.with_name(path.name + ".partial")
    if path.exists() or expected < 1:
        raise CaptureError("Need a new output path and a positive request count")
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        capture = Capture(output, expected)
        yield capture
        capture.complete()
        os.fsync(fd)
    os.link(partial, path)  # Same directory, atomically refuses overwrites.
    partial.unlink()


def validate(args):
    pairs = list(zip(args, args[1:]))
    for key, value in {"--max-samples": "1", "--max-connections": "1",
                       "--max-retries": "0", "--model": "vllm/" + MODEL}.items():
        if [v for k, v in pairs if k == key] != [value]:
            raise CaptureError("Use the pinned single-request local vLLM eval command")
    settings = [v for k, v in pairs if k == "-M"]
    expected = [f"host={HOST}", "enable_prompt_tokens_details=true", "configure_logging=true"]
    expected += [f"{k[2:].replace('-', '_')}={v}" for k, v in VALUES.items()]
    arm = ARM_A if ARM_A in settings else ARM_B
    if args[:1] != ["eval"] or sorted(settings) != sorted(expected + [arm]):
        raise CaptureError("Unexpected Inspect model arguments")
    return arm


def check_command(command, host, port, arm):
    # Allow only this pilot's fixed configuration. Do not log the command,
    # parse any API key as a flag, or persist any argument values.
    if (host != HOST or port is not None or len(command) < 7 or
            command[:6] != ["vllm", "serve", MODEL, "--host", HOST, "--api-key"]
            or not command[6] or command[6].startswith("-")):
        raise CaptureError("Expected a new, local managed vLLM server")
    expected = {**VALUES, "--enable-prompt-tokens-details": None}
    if arm == ARM_B:
        expected["--no-enable-prefix-caching"] = None
    flags = ["--host", "--api-key"]
    args = iter(command[7:])
    for flag in args:
        if flag not in expected:
            raise CaptureError("Duplicate or unexpected launch argument")
        value = expected.pop(flag)
        if value is not None and next(args, None) != value:
            raise CaptureError("Unexpected launch argument value")
        flags.append(flag)
    if expected:
        raise CaptureError("Incomplete launch arguments")
    return flags + ["--port"]


def guarded_launch(original, terminate, capture, path, arm):
    def launch(command, host="0.0.0.0", port=None, env=None):
        if capture.failure or capture.endpoint is not None:
            capture.reject("Server restart during evaluation")
        try:
            flags = check_command(command, host, port, arm)
        except CaptureError as exc:
            capture.reject(str(exc))
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as audit:
            process, actual_port, full = original(command, host=host, port=port, env=env)
            try:
                if (type(actual_port) is not int or not 0 < actual_port < 65536 or
                        full != command + ["--port", str(actual_port)]):
                    capture.reject("Unexpected final vLLM launch command")
                # Inspect's start_local_server uses localhost in its returned URL.
                capture.endpoint = ("localhost", actual_port)
                json.dump({"host": host, "flags": flags, "port": actual_port}, audit)
                audit.flush()
            except BaseException:
                terminate(process)
                raise
        return process, actual_port, full
    return launch


def run(args, path, expected):
    arm = validate(args)
    if os.getenv("VLLM_BASE_URL") or os.getenv("VLLM_DEFAULT_SERVER_ARGS"):
        raise CaptureError("Clear inherited vLLM URL and server arguments")
    # Restrict hooks to the VLLMAPI instance's own HTTP client in this process.
    # Inspect initializes this client lazily after its managed server starts.
    if args[:2] == ["eval", "inspect_evals/gsm8k"]:
        # Register the exact pinned task before broad plugin discovery. Some
        # archive installs lack auxiliary data for other evaluations.
        from inspect_evals.gsm8k.gsm8k import gsm8k  # noqa: F401
    from inspect_ai._cli.main import main as inspect_main
    from inspect_ai._util import local_server
    from inspect_ai.model._providers.vllm import VLLMAPI
    original = VLLMAPI._create_http_client
    with sidecar(path, expected) as capture:
        def instrument(provider):
            if capture.endpoint is None:
                capture.reject("No managed vLLM launch observed")
            return capture.attach(original(provider))

        launch = guarded_launch(local_server.launch_server_cmd, local_server.terminate_process,
                                capture, path.with_name("launch.json"), arm)
        with (patch.object(VLLMAPI, "_create_http_client", instrument),
              patch.object(local_server, "launch_server_cmd", launch),
              patch.object(sys, "argv", ["inspect", *args])):
            try:
                inspect_main()
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("inspect_args", nargs=argparse.REMAINDER)
    ns = parser.parse_args()
    if ns.inspect_args[:1] != ["--"]:
        parser.error("Separate the Inspect eval command with --")
    try:
        run(ns.inspect_args[1:], ns.out.absolute(), ns.expected)
    except (OSError, CaptureError) as exc:
        parser.exit(3, f"Capture failed. Preserve this pass for review. {exc}\n")


if __name__ == "__main__":
    main()
