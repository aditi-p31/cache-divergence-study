"""Inspect AI logs in compare and replay import. Uses a stand-in for Inspect, so it runs without it."""
import contextlib
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import compare
import inspect_compare
import inspect_session
import replay

LOGS = {}       # file name: the log that the stand-in returns
MODEL = "vllm/m"


NUMBERS = iter(range(10 ** 6))


def reply(text, reused=0, origin="agent", model="m", cache=None, tools=(), span=None, prompt="p"):
    message = NS(role="assistant", content=text, tool_calls=[
        NS(function="f", arguments=t, id="c", type="function") for t in tools])
    return NS(event="model", input=[NS(role="user", content=prompt, id=str(next(NUMBERS)))], origin=origin, model=model, cache=cache, error=None, pending=None, span_id=span,
              output=NS(choices=[NS(message=message)], usage=NS(input_tokens_cache_read=reused)))


def sample(name, grade, answer="a", reused=0, epoch=1, question="q", error=None, tools=(), limit=None, calls=None):
    if grade is None or isinstance(grade, dict):
        scores = grade
    else:
        scores = {"match": NS(value=grade)}
    return NS(id=name, epoch=epoch, input=question, target="t", choices=None, error=error,
              limit=NS(type=limit) if limit else None, scores=scores, output=NS(completion=answer, choices=[1]),
              events=[NS(event="info")] + (calls if calls is not None else [reply(answer, reused, tools=tools)]))


def log(samples, status="success", task="gsm8k", model=MODEL, prefix=True, generate=None, dataset="d", version=1,
        steps=(), scorer=None, limits=None, run=None, roles=None, sandbox=None, scorers=None):
    spec = NS(task=task, model=model, model_args=dict(enable_prefix_caching=prefix), task_args={}, packages={},
              model_generate_config=generate or {}, model_base_url=None, config=NS(epochs=1, **(limits or {})),
              dataset=NS(name=dataset), task_version=version, solver_args=None, revision=None,
              eval_id=run or "run%d" % next(NUMBERS), model_roles=roles, sandbox=sandbox,
              scorers=scorers or [NS(name="match", options=scorer or {})])
    return NS(status=status, eval=spec, samples=samples,
              plan=NS(config={}, steps=[NS(solver="generate", params=p) for p in steps]))


def fake_inspect():
    module = ModuleType("inspect_ai.log")

    def read(path, header_only=False):
        return LOGS[Path(path).name]

    def rows(path, all_samples_required=True, exclude_fields=None):
        assert not all_samples_required
        return iter(LOGS[Path(path).name].samples)

    def one(path, name, epoch, resolve_attachments=False):
        return next(s for s in LOGS[Path(path).name].samples if (s.id, s.epoch) == (name, epoch))

    module.read_eval_log, module.read_eval_log_samples, module.read_eval_log_sample = read, rows, one
    return {"inspect_ai": ModuleType("inspect_ai"), "inspect_ai.log": module}


class Logs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.addCleanup(LOGS.clear)
        stand_in = patch.dict(sys.modules, fake_inspect())
        stand_in.start()
        self.addCleanup(stand_in.stop)

    def save(self, name, value):
        LOGS[name] = value
        path = self.folder / name
        path.write_bytes(b"x")
        return str(path)

    def run_main(self, module, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = module.main(list(argv))
        return code, out.getvalue()

    def compare(self, *argv):
        code, out = self.run_main(compare, *argv, "--json")
        result = json.loads(out)
        self.assertEqual(result["exit_code"], code)
        return result


class Compare(Logs):
    def pair(self, on, off, **kwargs):
        return self.save("on.eval", log(on)), self.save("off.eval", log(off, prefix=False, **kwargs))

    def one(self, on, off, *argv, **kwargs):
        """Compare and return (result, first scorer)."""
        result = self.compare(*self.pair(on, off, **kwargs), *argv)
        return result, (result.get("scorers") or [None])[0]

    def test_offline_trial_matches_its_guide(self):
        examples = Path(__file__).parent / "examples"
        with ZipFile(examples / "inspect-routing.zip") as archive:
            names = ("on", "off", "on-repeat", "off-repeat", "steady", "unknown")
            self.assertCountEqual(archive.namelist(), ["README.md"] + [n + ".json" for n in names])
            self.assertEqual(archive.read("README.md"), (examples / "inspect/ROUTING.md").read_bytes())
            grades = {}
            for name in names:
                log = json.loads(archive.read(name + ".json"))
                grades[name] = {s["id"]: s["scores"]["queue"]["value"] for s in log["samples"]}
                self.assertEqual(len(grades[name]), 5)
                self.assertEqual(list(grades[name].values()).count("C"), 4)
            self.assertEqual(grades["on"], grades["on-repeat"])
            self.assertEqual(grades["off"], grades["off-repeat"])
            self.assertEqual(grades["steady"], grades["off"])
            self.assertEqual({k for k in grades["on"] if grades["on"][k] != grades["off"][k]},
                             {"address", "refund"})

    def test_missing_counts_are_not_zero(self):
        on, unknown = self.pair([sample("x", "C", "yes", 8)], [sample("x", "I", "no", None)])
        for args in ((on, unknown), (unknown, on)):
            code, text = self.run_main(compare, *args)
            self.assertEqual(code, 2)
            self.assertIn("off.eval (cache use unknown", text)
            self.assertNotIn("cache used in 0 samples", text)
            self.assertNotIn("without the cache", text)
            report = self.compare(*args)
            self.assertEqual(report["samples_with_reuse"], [1, 0])
            self.assertEqual(report["samples_without_cache_count"], [0, 1])

    def test_explicit_zero_keeps_its_label(self):
        pair = self.pair([sample("x", "C", "yes", 8)], [sample("x", "C", "yes", 0)])
        code, text = self.run_main(compare, *pair)
        self.assertEqual(code, 0)
        self.assertIn("without the cache", text)
        self.assertIn("off.eval (cache used in 0 samples)", text)

    def test_missing_counts_on_repeat_follow_reordered_files(self):
        pair = self.pair([sample("x", "C", "yes", 8)], [sample("x", "I", "no")])
        missing = self.save("missing.eval", log([sample("x", "I", "no", None)]))
        hot = self.save("hot.eval", log([sample("x", "C", "yes", 8)]))
        args = (*pair, "--again", missing, hot)
        self.assertEqual(self.compare(*args)["samples_without_cache_count"], [0, 0, 0, 1])
        code, text = self.run_main(compare, *args)
        self.assertEqual(code, 2)
        self.assertIn("missing.eval (cache use unknown", text)
        self.assertIn("off.eval (cache used in 0 samples)", text)

    def test_partial_counts_only_cover_the_rows_shown(self):
        pair = self.pair([sample(str(i), "C", "a", 8) for i in range(5)],
                         [sample(str(i), "C", "a", 0 if i else None) for i in range(5)])
        result = self.compare(*pair)
        self.assertEqual((result["samples"], result["not_compared"]["no_cache_count"]), (4, 1))
        self.assertEqual(result["samples_without_cache_count"], [0, 0])
        code, text = self.run_main(compare, *pair, "--skip-hit-check")
        self.assertEqual(code, 0)
        self.assertIn("off.eval (cache used in 0 of 4 measured samples, 1 unknown)", text)
        self.assertIn("second run", text)
        self.assertEqual(self.compare(*pair, "--skip-hit-check")["samples_without_cache_count"], [0, 1])

    def test_partial_counts_cannot_prove_both_runs_cold(self):
        pair = self.pair([sample("x", "C", "yes", None), sample("y", "C")],
                         [sample("x", "I", "no"), sample("y", "C")])
        code, text = self.run_main(compare, *pair)
        self.assertEqual(code, 2)
        self.assertIn("some cache counts are missing", text)
        self.assertNotIn("nothing was reused", text)

    def test_invalid_cache_contrast_has_neutral_labels(self):
        for left, right in ((0, 0), (64, 16)):
            with self.subTest(left=left, right=right):
                pair = self.pair([sample("x", "C", "yes", left)], [sample("x", "I", "no", right)])
                code, text = self.run_main(compare, *pair)
                self.assertEqual(code, 2)
                self.assertIn("run A", text)
                self.assertIn("run B", text)
                self.assertNotIn("with the cache", text)
                self.assertNotIn("without the cache", text)
                self.assertIn("NO RESULT", text)

    def test_a_lost_answer_is_found_in_either_order(self):
        on, off = self.pair([sample("q1", "C", "x", 64), sample("q10", "I", "y", 64), sample("q2", "C", "z", 64)],
                            [sample("q1", "C", "x"), sample("q10", "C", "w"), sample("q2", "I", "v")])
        for order in ((on, off), (off, on)):
            result = self.compare(*order)
            score, = result["scorers"]
            self.assertEqual((result["status"], result["samples"], result["answers_changed_samples"]),
                             ("changed", 3, ["q2", "q10"]))
            self.assertEqual((score["samples"], score["better_with_cache"], score["worse_with_cache"]),
                             (["q2", "q10"], 1, 1))
            # The totals hide it. That is why each sample is compared.
            self.assertEqual(score["with_cache"], score["without_cache"])
            self.assertEqual(result["settings_that_differ"], ["model.enable_prefix_caching"])
            self.assertEqual(result["files"], ["on.eval", "off.eval"])

    def test_screen_text_shows_no_question_or_answer(self):
        on, off = self.pair([sample("q1", "C", "PRIVATE1", 64, question="PRIVATE2")],
                            [sample("q1", "I", "PRIVATE3", question="PRIVATE2")])
        code, out = self.run_main(compare, on, off)
        self.assertEqual(code, 1)
        self.assertNotIn("PRIVATE", out)
        self.assertIn("1 of 1 samples changed grade.", out)
        self.assertIn("--again", out)

    def test_same(self):
        on, off = self.pair([sample("q1", "C", "x", 64)], [sample("q1", "C", "y")])
        code, out = self.run_main(compare, on, off)
        self.assertEqual(code, 0)
        self.assertIn("No grade changed. The cache was used in 1 of 1 samples.", out)
        self.assertIn("What the model wrote changed in 1 of 1 samples: q1.", out)

    def test_no_result_without_proof_of_the_cache(self):
        for on, off, word in ((64, 64, "in both runs"), (0, 0, "not used in either"),
                              (None, None, "no cache counts"), (64, None, "off.eval")):
            with self.subTest(word=word):
                result, _ = self.one([sample("q1", "C", "x", on)], [sample("q1", "I", "y", off)])
                self.assertEqual((result["status"], result["exit_code"]), ("no_result", 2))
                self.assertIn(word, result["reason"])
                skipped = self.compare(*self.pair([sample("q1", "C", "x", on)], [sample("q1", "I", "y", off)]),
                                       "--skip-hit-check")
                self.assertEqual((skipped["status"], skipped["files"]), ("changed", ["on.eval", "off.eval"]))

    def test_a_count_that_is_missing_is_not_a_zero(self):
        ten = range(10)
        # Only one of ten calls without the cache has a count. That proves nothing about the other nine.
        result, _ = self.one([sample("q%d" % i, "C", "x", 64) for i in ten],
                             [sample("q%d" % i, "C", "x", 0 if i == 0 else None) for i in ten])
        self.assertEqual((result["status"], result["samples"], result["not_compared"]["no_cache_count"]),
                         ("no_result", 1, 9))
        # One call of a sample without a count, the other one with zero.
        two = [sample("q1", "C", calls=[reply("a", 0), reply("b", None)])]
        self.assertIn("no cache counts", self.one([sample("q1", "C", calls=[reply("a", 9), reply("b", 9)])], two)[0]["reason"])

    def test_too_little_reuse_is_no_all_clear(self):
        result, _ = self.one([sample("q%d" % i, "C", "x", 64 if i < 7 else 0) for i in range(10)],
                             [sample("q%d" % i, "C", "x") for i in range(10)])
        self.assertEqual(result["status"], "no_result")
        self.assertIn("Only 7 of 10", result["reason"])
        # Reuse in samples that were left out does not count.
        result, _ = self.one([sample("q%d" % i, "C", "x", 64 if i < 2 else 0) for i in range(12)],
                             [sample("q%d" % i, "C", "x", error="e" if i < 2 else None) for i in range(12)])
        self.assertIn("not used in either", result["reason"])

    def test_changes_that_are_not_the_cache(self):
        result, score = self.one([sample("q1", "C", "x", 64), sample("q2", "C", "x", 0)],
                                 [sample("q1", "I", "x"), sample("q2", "I", "y")])
        self.assertEqual((result["status"], score["changed"], score["scorer_changed_alone"],
                          score["changed_without_reuse"]), ("no_result", 0, 1, 1))

    def test_the_grading_model_is_kept_apart(self):
        def graded(name, grade, own, grader, origin="scorer"):
            return sample(name, grade, calls=[reply("a", own), reply("GRADE", grader, origin)])
        # The answer did not change. The model that grades used the cache.
        result, score = self.one([graded("q1", "I", 64, 64)], [graded("q1", "C", 0, 0)])
        self.assertEqual((result["status"], score["grader_used_cache"], score["scorer_changed_alone"]), ("no_result", 1, 0))
        self.assertIn("grades used a cache", result["reason"])
        # Only the grader used the cache, so nothing is known about the answers.
        result, _ = self.one([graded("q1", "C", 0, 64)], [graded("q1", "C", 0, 0)])
        self.assertIn("not used in either", result["reason"])

    def test_old_logs_name_the_grader_by_its_span(self):
        def old(name, grade, own, grader):
            events = [NS(event="span_begin", id="1", parent_id=None, type="solvers"), reply("a", own, None, span="1"),
                      NS(event="span_begin", id="2", parent_id=None, type="scorers"),
                      NS(event="span_begin", id="3", parent_id="2", type="x"), reply("G", grader, None, span="3")]
            return sample(name, grade, calls=events)
        result, _ = self.one([old("q1", "C", 0, 64)], [old("q1", "C", 0, 0)])
        self.assertIn("not used in either", result["reason"])

    def test_a_missing_grade_is_not_a_changed_grade(self):
        on = [sample("q1", "C", "x", 64)]
        result, _ = self.one(on, [sample("q1", None, "y")])
        self.assertEqual((result["status"], result["scorers"]), ("no_result", []))
        self.assertIn("share no scorer", result["reason"])
        # Inspect stores "not a number" when the grading itself failed.
        for lost in (float("nan"), {"a": float("nan")}, [1, float("nan")], None):
            result, _ = self.one(on, [sample("q1", {"match": NS(value=lost)}, "y")])
            self.assertEqual((result["status"], result["scorers"]), ("no_result", []))
        lost = {"match": NS(value=float("nan"))}
        self.assertEqual(self.one([sample("q1", lost, "x", 64)], [sample("q1", lost, "x")])[0]["status"], "no_result")
        both = [sample("q1", {"match": NS(value="C"), "extra": NS(value=1)}, "x", 64)]
        result, score = self.one(both, [sample("q1", "C", "y")])
        self.assertEqual((result["status"], result["scorers_in_one_run_only"], score["scorer"]), ("same", ["extra"], "match"))
        ten = range(10)
        result, score = self.one([sample("q%d" % i, "C", "x", 64) for i in ten],
                                 [sample("q%d" % i, "C" if i else None, "y") for i in ten])
        self.assertEqual((result["status"], score["samples_graded"], score["without_score"]), ("same", 9, 1))

    def test_equal_grades_in_another_form(self):
        values = [(0, 0.0), (1, True), ({"a": 1}, {"a": 1.0}), ([1, 2], (1.0, 2.0))]
        result, score = self.one(
            [sample("q%d" % i, {"m": NS(value=a)}, "x", 64) for i, (a, _) in enumerate(values)],
            [sample("q%d" % i, {"m": NS(value=b)}, "y") for i, (_, b) in enumerate(values)])
        self.assertEqual((result["status"], score["changed"], score["with_cache"]), ("same", 0, None))

    def test_tool_calls_count_as_what_the_model_wrote(self):
        result, _ = self.one([sample("q1", "C", "done", 64, tools=[{"a": 1}])],
                             [sample("q1", "I", "done", tools=[{"a": 2}])])
        self.assertEqual((result["status"], result["answers_changed"]), ("changed", 1))

    def test_again_keeps_only_what_repeats(self):
        on, off = self.pair([sample("q1", "C", "x", 64), sample("q2", "C", "x", 64)],
                            [sample("q1", "I", "y"), sample("q2", "I", "y")])
        on2 = self.save("on2.eval", log([sample("q1", "C", "x", 64), sample("q2", "I", "z", 64)]))
        off2 = self.save("off2.eval", log([sample("q1", "I", "y"), sample("q2", "I", "y")], prefix=False))
        # Each pair may come in its own order.
        for argv in ((on, off, "--again", on2, off2), (off, on, "--again", on2, off2)):
            result = self.compare(*argv)
            score, = result["scorers"]
            self.assertEqual((result["status"], score["samples"], score["changed_by_itself"]), ("changed", ["q1"], 1))

    def test_again_needs_a_real_change_in_both_pairs(self):
        on, off = self.pair([sample("q1", "C", "x", 64), sample("q2", "C", "x", 64)],
                            [sample("q1", "I", "y"), sample("q2", "C", "x")])
        for second in (sample("q1", "C", "y", 64), sample("q1", "C", "x", 0)):
            on2 = self.save("on2.eval", log([second, sample("q2", "C", "x", 64)]))
            off2 = self.save("off2.eval", log([sample("q1", "I", "y"), sample("q2", "C", "x")]))
            result = self.compare(on, off, "--again", on2, off2)
            self.assertEqual((result["status"], result["scorers"][0]["changed"]), ("no_result", 0))

    def test_copies_of_a_run_are_refused(self):
        on, off = self.pair([sample("q1", "C", "x", 64)], [sample("q1", "I", "y")])
        copy = self.save("copy.eval", LOGS["on.eval"])
        for argv in ((on, on), (on, copy), (on, off, "--again", copy, off)):
            self.assertIn("the same run", self.compare(*argv)["reason"])

    def test_samples_that_cannot_be_compared(self):
        kept = range(10)
        result, _ = self.one(
            [sample("q%d" % i, "C", "x", 64) for i in kept] + [
                sample("input", "C", "x", 64, question="1"), sample("failed", "C", "x", 64, error="e"),
                sample("copied", "C", calls=[reply("a", 64), reply("b", 0, cache="read")]),
                sample("silent", "C", calls=[]), sample("slow", "C", "x", 64), sample("alone", "C", "x", 64)],
            [sample("q%d" % i, "C", "x") for i in kept] + [
                sample("input", "I", "y", question="2"), sample("failed", "I", "y"), sample("copied", "I", "y"),
                sample("silent", "I", "y"), sample("slow", "I", "y", limit="time")])
        self.assertEqual(result["samples"], 10)
        self.assertEqual(result["not_compared"], dict(
            in_one_run_only=1, other_input=1, unfinished=1, inspect_response_cache=1, no_model_call=1, stopped=1,
            no_cache_count=0, other_request=0, invalidated=0))
        self.assertEqual((result["status"], result["reason"]), ("no_result", "Too few samples can be compared. See above."))

    def test_another_prompt_for_the_same_input(self):
        def asked(prompt, grade, reused):
            return [sample("q1", grade, calls=[reply("ANSWER: A", reused, prompt=prompt)])]
        logs = self.pair(asked("A) 1 B) 2", "C", 64), asked("A) 2 B) 1", "I", 0))
        result = self.compare(*logs)
        self.assertEqual((result["status"], result["exit_code"]), ("no_result", 2))
        self.assertIn("1 were asked with another first request", result["reason"])
        named = self.save("off.eval", log(asked("another", "I", 0), prefix=False, steps=[dict(template="t")]))
        self.assertIn("These settings differ: task.solver.", self.compare(logs[0], named)["reason"])
        logs = self.pair(asked("A) 1 B) 2", "C", 64), asked("A) 2 B) 1", "I", 0))
        self.assertEqual(self.compare(*logs, "--skip-hit-check")["samples"], 1)

    def test_a_sample_marked_invalid_is_left_out(self):
        bad = sample("q1", "I", "y")
        bad.invalidation = NS(reason="r")
        self.assertIn("marked invalid", self.one([sample("q1", "C", "x", 64)], [bad])[0]["reason"])

    def test_two_samples_with_one_id_are_refused(self):
        twice = [sample(1, "C", "x", 64), sample("1", "C", "x", 64)]
        self.assertIn("have the ID 1", self.one(twice, twice)[0]["reason"])

    def test_a_message_limit_is_a_normal_end(self):
        self.assertEqual(self.one([sample("q1", "C", "x", 64, limit="message")], [sample("q1", "C", "x")])[0]["status"],
                         "same")

    def test_different_runs_are_refused(self):
        good = self.save("on.eval", log([sample("q1", "C", "x", 64)]))
        for other, word in ((dict(task="x"), "task"), (dict(dataset="x"), "dataset"), (dict(model="vllm/n"), "model"),
                            (dict(status="error"), "did not finish")):
            bad = self.save("off.eval", log([sample("q1", "C", "x")], **other))
            self.assertIn(word, self.compare(good, bad)["reason"])
        self.assertIn("There is no file", self.compare(good, "missing.eval")["reason"])
        report = self.folder / "report.json"
        report.write_text('{"tool": "llm-cachecheck"}')
        self.assertIn("not an Inspect log", self.compare(good, str(report))["reason"])

    def test_model_names(self):
        same = inspect_compare.same_model
        self.assertTrue(same("vllm/meta/L", "openai-api/local/meta/L"))
        self.assertTrue(same("vllm/meta/L", "openai-api/local/L"))
        self.assertFalse(same("vllm/meta/L", "vllm/other/L"))
        self.assertFalse(same("vllm/L", "vllm/K"))

    def test_only_the_cache_may_differ(self):
        on, changed = [sample("q1", "C", "x", 64)], [sample("q1", "I", "y")]
        for other, name in ((dict(generate=dict(top_p=0.5)), "generate.top_p"), (dict(version=2), "task.version"),
                            (dict(steps=[dict(template="t")]), "task.solver"),
                            (dict(scorer=dict(numeric=False)), "scorer.match"),
                            (dict(limits=dict(message_limit=3)), "limit.message_limit"),
                            (dict(generate=dict(extra_body={"cache_prompt": False, "top_k": 1})), "generate.extra_body")):
            result, _ = self.one(on, changed, **other)
            self.assertEqual((result["status"], result["other_possible_causes"]), ("no_result", [name]))
            self.assertIn(name, result["reason"])
            logs = self.pair(on, changed, **other)
            self.assertEqual(self.compare(*logs, "--skip-hit-check")["status"], "changed")
            self.assertIn("can be the reason: " + name, self.run_main(compare, *logs, "--skip-hit-check")[1])
        def grader(name, **args):
            return dict(roles={"grader": dict(model=name, config={}, base_url=None, args=args)})
        pair = [NS(name="match", options={"location": "begin"}), NS(name="match", options={"location": "any"})]
        other = [NS(name="match", options={"location": "exact"}), pair[1]]
        for a, b, names in ((grader("a"), grader("b"), ["role.grader"]), (dict(sandbox="docker"), {}, ["task.sandbox"]),
                            (dict(scorers=pair), dict(scorers=other), ["scorer.match"])):
            logs = self.save("on.eval", log(on, **a)), self.save("off.eval", log(changed, prefix=False, **b))
            self.assertEqual(self.compare(*logs)["other_possible_causes"], names)
        logs = (self.save("on.eval", log(on, **grader("a", enable_prefix_caching=True))),
                self.save("off.eval", log(changed, prefix=False, **grader("a", enable_prefix_caching=False))))
        self.assertEqual(self.compare(*logs)["status"], "changed")
        for switch in (dict(cache_prompt=False), dict(extra_body={"cache_prompt": False})):
            self.assertEqual(self.one(on, changed, generate=switch)[0]["status"], "changed")

    def test_numbers_epochs_and_scorers(self):
        on, off = self.pair(
            [sample("a", {"f1": NS(value=0.5), "note": NS(value="long")}, "x", 64, epoch=e) for e in (1, 2)],
            [sample("a", {"f1": NS(value=0.25 * e), "note": NS(value="long")}, "y", epoch=e) for e in (1, 2)])
        result = self.compare(on, off)
        self.assertEqual([s["samples"] for s in result["scorers"]], [["a (epoch 1)"], []])
        self.assertIn("0.375 on average", self.run_main(compare, on, off)[1])
        self.assertEqual(self.compare(on, off, "--scorer", "note")["status"], "same")
        self.assertIn("They share: f1, note", self.compare(on, off, "--scorer", "x")["reason"])

    def test_a_folder_with_one_log(self):
        self.pair([sample("q1", "C", "x", 64)], [sample("q1", "C", "y")])
        self.assertIn("2 Inspect logs", self.compare(str(self.folder), str(self.folder))["reason"])
        (self.folder / "sub").mkdir()
        (self.folder / "sub" / "off.eval").write_bytes(b"x")
        self.assertEqual(self.compare(str(self.folder / "on.eval"), str(self.folder / "sub"))["status"], "same")

    def test_without_inspect(self):
        logs = self.pair([sample("q1", "C", "x", 64)], [sample("q1", "C", "y")])
        with patch.dict(sys.modules, {"inspect_ai": None, "inspect_ai.log": None}):
            self.assertIn("pip install llm-cachecheck", self.compare(*logs)["reason"])

    def test_json_logs_are_told_from_reports(self):
        path = self.folder / "log.json"
        path.write_text('{\n  "version": 2,\n  "status": "success",\n  "eval": {}}')
        self.assertTrue(inspect_compare.is_log(path))
        path.write_text('{"tool": "llm-cachecheck", "schema_version": 1, "status": "x"}')
        self.assertFalse(inspect_compare.is_log(path))
        self.assertFalse(inspect_compare.is_log(""))


START = datetime(2026, 1, 1)


def call(number, messages, text, at=None, **changes):
    request = dict(tools=None, tool_choice=None, extra_headers={"x-irid": "i%d" % number}, model="m", temperature=0,
                   max_tokens=64, messages=messages, extra_body={"cache_prompt": True})
    response = dict(id="r%d" % number, model="m", object="chat.completion", choices=[
        dict(index=0, finish_reason="stop", message=dict(role="assistant", content=text))],
        usage=dict(prompt_tokens=20 * number, completion_tokens=3, total_tokens=20 * number + 3,
                   prompt_tokens_details=dict(cached_tokens=0)))
    event = NS(event="model", cache=None, pending=None, error=None, completed=START + timedelta(seconds=2 * number + 1),
               timestamp=START + timedelta(seconds=2 * number if at is None else at), origin="agent", utility=None,
               retries=None, request_ids=None, call=NS(request=request, response=response, error=None, call_refs=None),
               output=NS(completion=text, choices=[NS(message=NS(tool_calls=None))]))
    for key, value in changes.items():
        setattr(event, key, value)
    return event


class Import(Logs):
    def session(self, name="s", epoch=1, answer="one", second=None, **changes):
        first = [dict(role="user", content="1?")]
        events = [call(1, first, "one"),
                  second or call(2, first + [dict(role="assistant", content=answer), dict(role="user", content="2?")],
                                 "two", **changes)]
        return NS(id=name, epoch=epoch, events=[NS(event="info")] + events, completed_at="now", error=None, limit=None,
                  error_retries=None)

    def load(self, samples, *argv):
        path = self.save("log.eval", log(samples))
        code, out = self.run_main(replay, "import", path, *argv)
        result = json.loads(out)
        self.assertEqual(result["exit_code"], code)
        return result

    def test_plan(self):
        plan = self.folder / "plan.json"
        result = self.load([self.session()], "--target", "2", "--out", str(plan))
        self.assertEqual((result["status"], result["requests"], result["history_status"]),
                         ("plan_written", 2, "append_only"))
        request = json.loads(plan.read_text())["requests"][0]
        self.assertEqual(set(request), {"model", "temperature", "max_tokens", "messages", "cache_prompt"})
        self.assertEqual(plan.stat().st_mode & 0o077, 0)
        self.assertEqual(json.loads(self.run_main(replay, "validate", str(plan))[1])["status"], "valid_plan")

    def test_compact_import_preserves_inspect_history_checks(self):
        plan = self.folder / "compact.json"
        result = self.load([self.session()], "--target", "2", "--compact", "--out", str(plan))
        self.assertEqual((result["status"], result["plan_schema_version"], result["history_status"]),
                         ("plan_written", 2, "append_only"))
        code, out = self.run_main(replay, "validate", str(plan), "--history", "append-only")
        self.assertEqual((code, json.loads(out)["status"]), (0, "valid_plan"))
        # The ordinary importer may fall back to unverified history. Compact plans must not.
        changed = self.load([self.session(answer="rewritten")], "--target", "2", "--compact")
        self.assertEqual(changed["exit_code"], 2)
        self.assertIn(changed["reason"], ("history_answer_changed", "history_prefix_changed"))
        self.assertEqual(self.load([self.session()], "--target", "2", "--compact",
                                   "--history", "transformed")["reason"], "compact_requires_append_only")

    def test_it_says_what_to_choose(self):
        two = [self.session("a"), self.session("b")]
        self.assertIn("These can be replayed: a, b.", self.load(two)["next_step"])
        cut = self.session("cut", retries=1)
        self.assertIn("These can be replayed: a.", self.load([two[0], cut])["next_step"])
        self.assertIn("No sample can be replayed. A request was sent more than once",
                      self.load([cut, self.session("cut2", retries=1)])["next_step"])
        self.assertIn("from 2 to 2", self.load(two, "--sample-id", "a")["next_step"])
        self.assertEqual(self.load(two, "--sample-id", "a", "--target", "2")["exit_code"], 0)
        epochs = [self.session("a", 1), self.session("a", 2)]
        self.assertEqual(self.load(epochs, "--target", "2")["exit_code"], 0)
        self.assertEqual(self.load(epochs, "--target", "2", "--epoch", "3")["exit_code"], 2)

    def test_rewritten_history_is_marked(self):
        result = self.load([self.session(answer="one ")], "--target", "2")
        self.assertEqual((result["exit_code"], result["history_status"]), (0, "unverified"))
        strict = self.load([self.session(answer="one ")], "--target", "2", "--history", "append-only")
        self.assertEqual((strict["exit_code"], strict["reason"]), (2, "history_answer_changed"))

    def test_unsafe_sessions_are_refused(self):
        for reason, changes in (("inspect_response_cache", dict(cache="read")), ("retried_call", dict(retries=1)),
                                ("overlapping_calls", dict(at=1)), ("missing_raw_call", dict(call=None)),
                                ("several_models_or_a_scorer_call", dict(origin="scorer")),
                                ("reply_differs_from_log", dict(output=NS(completion="other", choices=[1]))),
                                ("retried_call", dict(request_ids=[NS(status=429), NS(status=200)]))):
            with self.subTest(reason=reason):
                result = self.load([self.session(**changes)], "--target", "2")
                self.assertEqual((result["exit_code"], result["reason"], result["position"]), (2, reason, 2))
                self.assertTrue(result["next_step"])

    def test_removed_text_and_unknown_headers(self):
        gone = [dict(role="user", content="attachment://" + "a" * 32)]
        self.assertEqual(self.load([self.session(second=call(2, gone, "two"))], "--target", "2")["reason"],
                         "removed_content")
        other = call(2, [dict(role="user", content="1?")], "two")
        other.call.request["extra_headers"] = {"route": "b"}
        self.assertEqual(self.load([self.session(second=other)], "--target", "2")["reason"], "unsupported_headers")

    def test_a_trace_still_needs_its_count(self):
        path = self.folder / "trace.jsonl"
        path.write_text("{}\n")
        self.assertEqual(json.loads(self.run_main(replay, "import", str(path), "--target", "2")[1])["reason"],
                         "invalid_arguments")

    def test_every_reason_of_the_importer_has_a_next_step(self):
        source = Path(inspect_session.__file__).read_text(encoding="utf-8")
        reasons = set(re.findall(r'"([a-z]+_[a-z_]+)"\)(?: from None)?\n', source)) - {"tool_calls"}
        self.assertGreater(len(reasons), 9)
        self.assertLessEqual(reasons, set(inspect_session.NEXT))


if __name__ == "__main__":
    unittest.main()
