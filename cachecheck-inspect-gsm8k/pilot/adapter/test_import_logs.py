"""Synthetic Inspect JSON and HTTP-usage fixtures. No inference."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import import_logs as imp
from llm_cachecheck import evaluation as ev


def fixture(arm, start, n):
    samples, usage = [], []
    for i in range(n):
        uid = f"chatcmpl-{arm}-{i}"
        cached = 16 if i and arm.startswith("A") else 0
        side = dict(id=uid, prompt_tokens=48, cached_tokens=cached)
        usage.append(side)
        correct = not (i == 1 and arm.startswith("A"))
        answer = "ANSWER: " + ("7" if correct else "8") + "\n"
        grade = {"value": "C" if correct else "I", "history": []}
        output = dict(model=imp.MODEL, response_id=uid, completion=answer,
                      choices=[dict(message=dict(role="assistant", content=answer), stop_reason="stop")],
                      usage=dict(input_tokens=48-cached, input_tokens_cache_read=cached))
        question = f"Question {i}?"
        model = dict(event="model", input=[], input_refs=[[0, 2]], output=copy.deepcopy(output),
                     config=dict(temperature=0, seed=42, max_retries=0, max_connections=1, max_tokens=512))
        model["output"]["choices"][0]["message"]["content"] = "attachment://response"
        score = dict(event="score", target="7", score=copy.deepcopy(grade), scorer="match",
                     scorer_args=dict(numeric=True))
        samples.append(dict(
            id=f"sample{i}", epoch=1, input=question, target="7", scores={"match": grade},
            output=output, events=[model, score], error_retries=[],
            events_data={"messages": [{"role": "system", "content": "attachment://fewshot"},
                                      {"role": "user", "content": question}]},
            attachments={"fewshot": "Examples × 10", "response": answer}))
    args = dict(host="127.0.0.1", dtype="bfloat16", generation_config="vllm",
                revision=imp.REVISION, tokenizer_revision=imp.REVISION,
                enable_prompt_tokens_details=True)
    args.update({"enable_prefix_caching": False} if arm.startswith("A") else
                {"no_enable_prefix_caching": True})
    spec = dict(task="inspect_evals/gsm8k", run_id="fixture-" + arm,
                task_args=dict(fewshot=10, fewshot_seed=42, shuffle_fewshot=True),
                config=dict(epochs=1, max_samples=1, limit=n),
                model="vllm/" + imp.MODEL, model_args=args, task_version=1,
                packages={"inspect_ai": "0.3.298"},
                scorers=[dict(name="match", options=dict(numeric=True))],
                dataset=dict(shuffled=False, sample_ids=[x["id"] for x in samples]))
    acc = sum(x["scores"]["match"]["value"] == "C" for x in samples) / n
    results = dict(total_samples=n, completed_samples=n,
                   scores=[dict(scorer="match", scored_samples=n,
                                metrics={"accuracy": {"value": acc}})])
    stats = dict(started_at=f"2026-01-01T0{start}:00:00Z",
                 completed_at=f"2026-01-01T0{start}:01:00Z")
    # Actual JSON sorting by stable sample IDs is independent of HTTP order.
    return dict(status="success", samples=samples[::-1], eval=spec, stats=stats, results=results), usage


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.n = 4
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.plan = self.root / "paired.csv"
        self.out = self.root / "private.csv"
        questions = [imp.sha(f"Question {i}?") for i in range(self.n)]
        self.plan.write_text(",".join(ev.FIELDS)+"\n" + "".join(
            f"{i},{q}" + "," * 24 + "\n" for i, q in enumerate(questions, 1)))
        patches = patch.multiple(imp, COUNT=self.n, PLAN=imp.sha("\n".join(questions)),
                                 TARGETS=imp.sha(imp.canonical(["7"] * self.n)))
        patches.start()
        self.addCleanup(patches.stop)
        self.logs = {arm: fixture(arm, i, self.n) for i, arm in enumerate(ev.RUNS)}
        self.log, self.usage = self.logs["B1"]
        self.first = self.log["samples"][-1]
        self.model = self.first["events"][0]

    def convert(self):
        for arm, (log, records) in self.logs.items():
            d = self.root / arm
            d.mkdir(exist_ok=True)
            (d / "inspect.json").write_text(json.dumps(log))
            (d / "usage.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
        imp.convert(self.root, self.plan, self.out)
        return list(ev.read_csv(self.out))

    def invalid(self, code):
        with self.assertRaisesRegex(imp.Invalid, code):
            self.convert()
        self.assertFalse(self.out.exists())

    def test_sorted_samples_and_canonical_prompt(self):
        rows = self.convert()
        messages = [{"role": "system", "content": "Examples × 10"},
                    {"role": "user", "content": "Question 0?"}]
        self.assertEqual(rows[0]["A1_prompt_sha256"], imp.sha(imp.canonical(messages)))
        self.assertEqual(rows[0]["A1_answer_sha256"], imp.sha("ANSWER: 7\n"))
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)
        self.assertNotIn("ANSWER", self.out.read_text())
        result = ev.analyze(rows, self.n, 75, imp.PLAN)
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(result["counts"]["replicated_B_only_correct"], 1)
        self.assertEqual(result["counts"]["stable_exposed"], 3)
        with self.assertRaises(FileExistsError):
            self.convert()

    def test_unsafe_unknowns_stay_blank_despite_inspect_zero(self):
        self.usage[0]["cached_tokens"] = None
        rows = self.convert()
        self.assertEqual(rows[0]["B1_cached_tokens"], "")
        self.assertIn("missing_telemetry", ev.analyze(rows, self.n, 75)["reasons"])

    def test_raw_zero_survives_omitted_inspect_count(self):
        for output in (self.first["output"], self.model["output"]):
            del output["usage"]["input_tokens_cache_read"]
        self.assertEqual(self.convert()[0]["B1_cached_tokens"], "0")

    def test_reordered_requests(self):
        self.usage.reverse()
        self.invalid("wrong_question_order")

    def test_duplicate_completion(self):
        self.usage[1] = self.usage[0]
        self.invalid("repeated_response_id")

    def test_extra_response(self):
        self.usage.append(self.usage[0])
        self.invalid("unmatched_usage_count")

    def test_disagreeing_exposure(self):
        self.usage[0]["cached_tokens"] = 3
        self.invalid("conflicting_cache_count")

    def test_boolean_is_not_zero(self):
        self.usage[0]["cached_tokens"] = False
        self.invalid("invalid_server_usage")

    def test_invalid_prompt_count(self):
        self.usage[0]["prompt_tokens"] += 1
        self.invalid("conflicting_prompt_count")

    def test_multiple_calls(self):
        self.first["events"].append(self.model)
        self.invalid("expected_one_call")

    def test_hidden_retry(self):
        self.model["retries"] = 1
        self.invalid("retry_or_unsupported_call")

    def test_inspect_cache(self):
        self.model["cache"] = "read"
        self.invalid("retry_or_unsupported_call")

    def test_wrong_flag(self):
        self.log["eval"]["model_args"]["no_enable_prefix_caching"] = False
        self.invalid("wrong_arm")

    def test_bad_chronology(self):
        self.log["stats"]["started_at"] = "2026-01-01T00:00:00Z"
        self.invalid("invalid_run_order")

    def test_changed_response(self):
        self.first["output"]["completion"] += "!"
        self.invalid("conflicting_model_output")

    def test_changed_grade(self):
        self.first["scores"]["match"]["value"] = "I"
        self.invalid("conflicting_score")

    def test_wrong_score_total(self):
        self.log["results"]["scores"][0]["metrics"]["accuracy"]["value"] = 0.75
        self.invalid("accuracy_mismatch")

    def test_changed_target(self):
        self.first["target"] = self.first["events"][1]["target"] = "10"
        self.invalid("wrong_targets_or_prefix")

    def test_modified_question(self):
        self.first["input"] += " "
        self.invalid("wrong_question_order")

    def test_ambiguous_usage(self):
        with self.assertRaises(imp.Invalid):
            json.loads('{"cached_tokens": 0, "cached_tokens": 20}', object_pairs_hook=imp.unique_keys)


if __name__ == "__main__":
    unittest.main()
