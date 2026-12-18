from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pilot


class PilotTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name)
        self.usage = [dict(id=f"chatcmpl-t{i}", cached_tokens=c, prompt_tokens=300)
                      for i, c in enumerate([0, 230])]
        self.log = {"status": "success", "eval": {"model": "vllm/" + pilot.MODEL}, "samples": []}
        for uid, row in zip((3, 7), self.usage):
            out = {"response_id": row["id"], "model": pilot.MODEL, "completion": str(uid),
                   "choices": [{"stop_reason": "stop", "message": {
                       "role": "assistant", "model": pilot.MODEL, "content": str(uid)}}],
                   "usage": {"input_tokens": 300-row["cached_tokens"],
                             "input_tokens_cache_read": row["cached_tokens"]}}
            event = {"event": "model", "model": "vllm/" + pilot.MODEL, "output": deepcopy(out)}
            self.log["samples"].append({"id": uid, "output": out, "events": [event]})
        self.flags = ["--enable-prompt-tokens-details"]

    def verify(self, arm="A"):
        pilot.save(self.d / "launch.json", dict(host="127.0.0.1", flags=self.flags, port=5001))
        pilot.save(self.d / "inspect.json", self.log)
        (self.d / "usage.jsonl").write_text("".join(json.dumps(s) + "\n" for s in self.usage))
        return pilot.verify_pass(self.d, arm, True)

    def test_preflight_hit(self):
        self.assertEqual(self.verify()["hits"], 1)

    def test_preflight_needs_more_than_counts(self):
        out = self.log["samples"][0]["output"]
        del out["completion"], out["choices"]
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_blank_preflight_response(self):
        sample = self.log["samples"][1]
        for out in (sample["output"], sample["events"][0]["output"]):
            out["completion"] = out["choices"][0]["message"]["content"] = "   "
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_preflight_nonempty_incorrect_answer_and_attachment(self):
        sample = self.log["samples"][0]
        # Exposure, not task accuracy, determines whether the study can start.
        sample["attachments"] = {"ref": "0"}
        for out in (sample["output"], sample["events"][0]["output"]):
            out["completion"] = out["choices"][0]["message"]["content"] = "0"
            out["choices"][0]["stop_reason"] = "max_tokens"
        sample["events"][0]["output"]["choices"][0]["message"]["content"] = "attachment://ref"
        self.assertEqual(self.verify()["hits"], 1)

    def test_unresolved_preflight_attachment(self):
        sample = self.log["samples"][0]
        sample["attachments"] = {}
        sample["events"][0]["output"]["choices"][0]["message"]["content"] = "attachment://missing"
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_preflight_model_mismatch(self):
        self.log["samples"][1]["events"][0]["output"]["model"] = "other"
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_preflight_provider_mismatch(self):
        self.log["eval"]["model"] = "other/" + pilot.MODEL
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_preflight_event_model_mismatch(self):
        self.log["samples"][1]["events"][0]["model"] = "other/" + pilot.MODEL
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_preflight_event_conflicts_with_sample(self):
        out = self.log["samples"][1]["events"][0]["output"]
        out["completion"] = out["choices"][0]["message"]["content"] = "changed"
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_preflight_stop_reason_conflict(self):
        self.log["samples"][1]["output"]["choices"][0]["stop_reason"] = "max_tokens"
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_invalid_preflight_choice(self):
        original = self.log["samples"][0]["output"]
        for field, value in (("stop_reason", "model_length"), ("role", "user"),
                             ("model", "other"), ("tool_calls", [{"name": "not_text"}]),
                             ("content", "does not match"), ("refusal", "blocked")):
            with self.subTest(field=field):
                out = deepcopy(original)
                choice = out["choices"][0]
                target = choice if field == "stop_reason" else choice["message"]
                target[field] = value
                with self.assertRaises(pilot.Stop):
                    pilot.preflight_answer({}, out)
        for choices in ([], [original["choices"][0]] * 2):
            with self.assertRaises(pilot.Stop):
                pilot.preflight_answer({}, dict(original, choices=choices))

    def test_wrong_usage_id(self):
        self.usage[0]["id"] += "x"
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_null_is_not_zero(self):
        self.usage[0]["cached_tokens"] = None
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_no_hit(self):
        self.usage[1]["cached_tokens"] = 0
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_control_reuse(self):
        self.flags.append("--no-enable-prefix-caching")
        with self.assertRaises(pilot.Stop):
            self.verify("B")

    def test_conflicting_usage(self):
        self.log["samples"][1]["output"]["usage"]["input_tokens_cache_read"] = 999999
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_preflight_retries(self):
        self.log["samples"][0]["events"][0]["retries"] = 1
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_preflight_order(self):
        self.usage.reverse()
        with self.assertRaises(pilot.Stop):
            self.verify()

    def test_control_pass(self):
        sample = self.log["samples"][1]
        for out in (sample["output"], sample["events"][0]["output"]):
            out["usage"].update(input_tokens=300, input_tokens_cache_read=0)
        self.flags.append("--no-enable-prefix-caching")
        self.usage[1]["cached_tokens"] = 0
        self.assertEqual(self.verify("B")["hits"], 0)

    def test_wrong_spelling(self):
        with self.assertRaises(pilot.Stop):
            self.verify("B")

    def test_overrides(self):
        with patch.dict("os.environ", {"VLLM_BASE_URL": "unused", "INSPECT_EVAL_CACHE": "1",
                                      "OPENAI_API_KEY": "unused", "VLLM_DEFAULT_SERVER_ARGS": "{}"}):
            env = pilot.environment()
        self.assertFalse(any(x in env for x in ("VLLM_BASE_URL", "INSPECT_EVAL_CACHE",
                                                "OPENAI_API_KEY", "VLLM_DEFAULT_SERVER_ARGS")))
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_arms(self):
        self.assertEqual(pilot.PASSES, ("A1", "B1", "B2", "A2"))
        for a in pilot.PASSES:
            args = pilot.command(a, self.d, False)
            self.assertEqual(args[args.index("--limit") + 1], "100")
            self.assertEqual(args[args.index("--max-tokens") + 1], "512")
            self.assertIn("inspect_evals/gsm8k", args)
            self.assertEqual("enable_prefix_caching=false" in args, a.startswith("A"))
            self.assertEqual("no_enable_prefix_caching=true" in args, a.startswith("B"))

    def test_output_is_exclusive(self):
        pilot.save(self.d / "frozen", {"state": 1})
        with self.assertRaises(FileExistsError):
            pilot.save(self.d / "frozen", {"state": 2})

    def test_budget_exhaustion(self):
        with self.assertRaises(pilot.Stop):
            pilot.execute([], self.d / "never", {}, -1)
        self.assertFalse((self.d / "never").exists())
