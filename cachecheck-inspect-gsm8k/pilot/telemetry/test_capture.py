"""Offline tests. The SDK integration case uses an in-memory transport only."""
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from capture import (ARM_A, ARM_B, HOST, MODEL, REVISION, Capture, CaptureError,
                     check_command, extract, guarded_launch, main, sidecar, validate)

try:
    import httpx2
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient
except ImportError:
    httpx2 = None


def completion(cached=0, identifier="chatcmpl-example"):
    return {
        "id": identifier, "object": "chat.completion", "model": "fixture",
        "created": 1, "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": "answer-to-exclude"}}],
        "usage": {"prompt_tokens": 23, "completion_tokens": 3, "total_tokens": 26,
                  "prompt_tokens_details": {"cached_tokens": cached}}
    }


def command():
    return ["vllm", "serve", MODEL, "--host", HOST, "--api-key", "private",
            "--revision", REVISION, "--dtype", "bfloat16",
            "--enable-prompt-tokens-details", "--tokenizer-revision", REVISION,
            "--generation-config", "vllm"]


def request(retry="0", host="localhost", stream=False, port=8080):
    url = SimpleNamespace(host=host, port=port, scheme="http", path="/v1/chat/completions")
    return SimpleNamespace(url=url, method="POST", headers={"x-stainless-retry-count": retry},
                           content=json.dumps({"stream": stream, "messages": ["private"]}))


def response(req, body, status=200, media="application/json"):
    async def aread():
        return json.dumps(body).encode()
    return SimpleNamespace(status_code=status, headers={"content-type": media},
                           request=req, aread=aread)


class TestCapture(unittest.IsolatedAsyncioTestCase):
    def test_explicit_zero_and_missing(self):
        self.assertEqual(extract(completion())["cached_tokens"], 0)
        for details in (None, {}, {"cached_tokens": None}):
            body = completion()
            body["usage"]["prompt_tokens_details"] = details
            self.assertIsNone(extract(body)["cached_tokens"])
        del body["usage"]["prompt_tokens_details"]
        self.assertIsNone(extract(body)["cached_tokens"])

    def test_invalid_counts_and_ids(self):
        for invalid in (-1, False, 24, 1.5, "0"):
            with self.assertRaises(CaptureError):
                extract(completion(invalid))
        for value in ("", None, "chatcmpl-id\ninfo", "answer-to-exclude"):
            with self.assertRaises(CaptureError):
                extract(completion(identifier=value))
        for value in (0, True, None, "23"):
            body = completion()
            body["usage"]["prompt_tokens"] = value
            with self.assertRaises(CaptureError):
                extract(body)

    async def test_invalid_transport_cannot_resume(self):
        for req in (request(retry="1"), request(retry=None), request(stream=True),
                    request(host="example.org")):
            cap = Capture(io.StringIO(), 1)
            with self.assertRaises(CaptureError):
                await cap.before(req)
            with self.assertRaises(CaptureError):
                await cap.before(request())
        for status, media in ((429, "application/json"), (200, "text/event-stream")):
            cap = Capture(io.StringIO(), 1)
            req = request()
            await cap.before(req)
            with self.assertRaises(CaptureError):
                await cap.after(response(req, completion(), status, media))

    async def test_duplicate_raw_counter(self):
        cap = Capture(io.StringIO(), 1)
        req = request()
        await cap.before(req)
        async def repeated():
            return json.dumps(completion()).replace(
                '"cached_tokens": 0', '"cached_tokens": 1, "cached_tokens": 0').encode()
        result = response(req, completion())
        result.aread = repeated
        with self.assertRaises(CaptureError):
            await cap.after(result)
        with self.assertRaises(CaptureError):
            cap.complete()

    async def test_duplicate_and_mismatched_endpoint(self):
        for port in (8080, 8081):
            cap = Capture(io.StringIO(), 2)
            req = request()
            await cap.before(req)
            await cap.after(response(req, completion()))
            with self.assertRaises(CaptureError):
                req = request(port=port)
                await cap.before(req)
                await cap.after(response(req, completion()))

    async def test_concurrent_or_retried(self):
        cap = Capture(io.StringIO(), 2)
        await cap.before(request())
        with self.assertRaises(CaptureError):
            await cap.before(request())
        with self.assertRaises(CaptureError):
            cap.complete()

    async def test_partial_null_count_is_preserved_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "usage.jsonl"
            with self.assertRaises(CaptureError):
                with sidecar(path, 1) as cap:
                    req = request()
                    await cap.before(req)
                    await cap.after(response(req, completion(None)))
            self.assertFalse(path.exists())
            self.assertIsNone(json.loads(Path(str(path) + ".partial").read_text())["cached_tokens"])
            with self.assertRaises(FileExistsError):
                with sidecar(path, 1):
                    pass

    async def test_fail_closed_after_successful_responses(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "usage.jsonl"
            with self.assertRaises(SystemExit):
                with sidecar(path, 1) as cap:
                    req = request()
                    await cap.before(req)
                    await cap.after(response(req, completion()))
                    raise SystemExit(1)
            self.assertFalse(path.exists())

    async def test_only_completed_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "usage.jsonl"
            with self.assertRaises(CaptureError):
                with sidecar(Path(d) / "missing", 2):
                    pass
            with sidecar(path, 2) as cap:
                for i in (0, 20):
                    req = request()
                    await cap.before(req)
                    await cap.after(response(req, completion(i, f"chatcmpl-{i}")))
                self.assertFalse(path.exists())
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(list(map(json.loads, path.read_text().splitlines())),
                             [{"id": f"chatcmpl-{i}", "prompt_tokens": 23, "cached_tokens": i} for i in (0, 20)])
            with self.assertRaises(CaptureError):
                with sidecar(path, 1):
                    pass

    def test_cli_boundary(self):
        args = ["eval", "fixture", "--model", "vllm/" + MODEL, "--max-retries", "0",
                "--max-connections", "1", "--max-samples", "1", "-M", "host=127.0.0.1",
                "-M", "enable_prompt_tokens_details=true", "-M", "configure_logging=true", "-M", "revision=" + REVISION,
                "-M", "tokenizer_revision=" + REVISION, "-M", "generation_config=vllm",
                "-M", "dtype=bfloat16", "-M", ARM_A]
        self.assertEqual(validate(args), ARM_A)
        self.assertEqual(validate(args[:-1] + [ARM_B]), ARM_B)
        with self.assertRaises(CaptureError):
            validate(args[:-1])
        with patch("capture.run") as run, patch.object(sys, "argv", [
                "capture.py", "--out", "usage.jsonl", "--expected", "100", "--", *args]):
            main()
            run.assert_called_once_with(args, Path("usage.jsonl").absolute(), 100)

    def test_expected_server_arguments(self):
        b = command() + ["--no-enable-prefix-caching"]
        self.assertIn("--no-enable-prefix-caching", check_command(b, HOST, None, ARM_B))
        for cmd, host, port, arm in (
            (command(), HOST, None, ARM_B), (b, HOST, None, ARM_A),
            (command(), "0.0.0.0", None, ARM_A), (command(), HOST, 8808, ARM_A),
            (command() + ["--enable-prompt-tokens-details"], HOST, None, ARM_A),
            (command() + ["--config", "other"], HOST, None, ARM_A),
            (command()[:-1] + ["auto"], HOST, None, ARM_A)
        ):
            with self.assertRaises(CaptureError):
                check_command(cmd, host, port, arm)

    def test_single_local_launch_and_redaction(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "launch.json"
            cap = Capture(io.StringIO(), 1)
            original = Mock(return_value=(None, 12345, command() + ["--port", "12345"]))
            launch = guarded_launch(original, Mock(), cap, path, ARM_A)
            launch(command(), host=HOST)
            self.assertEqual(cap.endpoint, ("localhost", 12345))
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(json.loads(path.read_text()), {
                "host": HOST, "port": 12345, "flags": [
                    "--host", "--api-key", "--revision", "--dtype", "--enable-prompt-tokens-details",
                    "--tokenizer-revision", "--generation-config", "--port"]})
            with self.assertRaises(CaptureError):
                launch(command(), host=HOST)
            self.assertEqual(original.call_count, 1)

    def test_stop_server_if_launch_changed(self):
        with tempfile.TemporaryDirectory() as d:
            terminate = Mock()
            cap = Capture(io.StringIO(), 1)
            original = Mock(return_value=("process", 9000, command() + ["--port", "8888"]))
            launch = guarded_launch(original, terminate, cap, Path(d) / "launch.json", ARM_A)
            with self.assertRaises(CaptureError):
                launch(command(), host=HOST)
            terminate.assert_called_once_with("process")

    @unittest.skipIf(httpx2 is None, "optional OpenAI + httpx2 dependencies unavailable")
    async def test_sdk_can_still_parse_and_only_usage_persists(self):
        async def serve(req):
            if req.url.path == "/v1/models":
                return httpx2.Response(200, json={"data": []})
            return httpx2.Response(200, json=completion())

        output = io.StringIO()
        cap = Capture(output, 1)
        http = cap.attach(DefaultAsyncHttpxClient(transport=httpx2.MockTransport(serve), trust_env=False))
        async with AsyncOpenAI(base_url="http://localhost:8080/v1", api_key="unused",
                               http_client=http, max_retries=0) as sdk:
            await http.get("http://localhost:8080/v1/models")
            result = await sdk.chat.completions.create(
                model="fixture", messages=[{"role": "user", "content": "private"}])
        self.assertEqual(result.choices[0].message.content, "answer-to-exclude")
        cap.complete()
        self.assertEqual(json.loads(output.getvalue()),
                         {"id": result.id, "prompt_tokens": 23, "cached_tokens": 0})


if __name__ == "__main__":
    unittest.main()
