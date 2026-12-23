"""Tests for the CI side: JUnit files, JSON Schemas, the GitHub action and the examples of CI.md.

Everything runs against the stand-ins of test_hosted.py, test_local_runtime.py and
test_local_servers.py. No provider is called, and nothing runs on GitHub or GitLab.
"""

import ast
import contextlib
import glob
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ElementTree
from unittest import mock

import cachecheck
import ci_report
import hosted
import local_runtime
import test_hosted
import test_local_runtime
import test_local_servers
import test_second_test

HERE = os.path.dirname(os.path.abspath(__file__))
CI = os.path.join(HERE, "examples", "ci")
KEY, StandIn = test_hosted.KEY, test_hosted.StandIn
PROMPT, ANSWER = "PLANTED-PROMPT-MARKER", "PLANTED-ANSWER-MARKER"
PIN = re.compile(r"[0-9a-f]{40}")
# Element: (attributes it may have, attributes it needs), from junit-10.xsd. See reference/CI.md, page 10.
JUNIT = {
    "testsuites": ("name time tests failures errors", ""),
    "testsuite": ("name tests failures errors group time skipped flakes timestamp hostname id "
                  "package file log url version", "name tests failures errors"),
    "properties": ("", ""), "property": ("name value", "name value"),
    "testcase": ("name time classname group", "name"),
    "failure": ("type message", ""), "skipped": ("type message", "")}


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def load(name):
    """A script of examples/ci as a module."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(CI, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def problems(value, schema, root=None, where="report"):
    """What does not fit a JSON Schema. Knows only the words that the shipped files use."""
    root = root or schema
    if "$ref" in schema:
        node = root
        for part in schema["$ref"].split("/")[1:]:
            node = node[part]
        return problems(value, node, root, where)
    words = {"$schema", "$defs", "title", "description", "type", "properties", "required", "items",
             "additionalProperties", "enum", "const", "pattern", "minimum", "maximum", "oneOf",
             "anyOf"}
    if set(schema) - words:
        raise AssertionError("the validator does not know %s" % (set(schema) - words))
    found = []

    def is_a(name):
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        return {"object": isinstance(value, dict), "array": isinstance(value, list),
                "string": isinstance(value, str), "boolean": isinstance(value, bool),
                "null": value is None, "number": number,
                "integer": number and int(value) == value}[name]

    kinds = schema.get("type", [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if kinds and not any(is_a(k) for k in kinds):
        return ["%s: %r is not %s" % (where, value, " or ".join(kinds))]
    for allowed in ([schema["const"]] if "const" in schema else None, schema.get("enum")):
        if allowed is not None and not any(value == a and type(value) is type(a) for a in allowed):
            found.append("%s: %r is not one of %s" % (where, value, allowed))
    if isinstance(value, str) and "pattern" in schema and not re.search(schema["pattern"], value):
        found.append("%s does not match" % where)
    if is_a("number") and not schema.get("minimum", value) <= value <= schema.get("maximum", value):
        found.append("%s: %s is out of range" % (where, value))
    if isinstance(value, dict):
        found += ["%s: no field %s" % (where, k) for k in schema.get("required", [])
                  if k not in value]
        for key, inner in value.items():
            known = schema.get("properties", {}).get(key, schema.get("additionalProperties"))
            if known is not None:
                found += problems(inner, known, root, "%s.%s" % (where, key))
            elif "properties" in schema:
                # The schema allows new fields. This test wants every field to be described.
                found.append("%s: the field %s is not in the schema" % (where, key))
    if isinstance(value, list) and "items" in schema:
        for i, inner in enumerate(value):
            found += problems(inner, schema["items"], root, "%s[%d]" % (where, i))
    if "oneOf" in schema or "anyOf" in schema:
        def fits(option):
            named = set(option.get("properties", {})) | set(option.get("required", []))
            return not problems({k: v for k, v in value.items() if k in named},
                                dict(option, properties=option.get("properties") or {
                                    k: {} for k in named}), root, where)
        good = sum(fits(option) for option in schema.get("oneOf", schema.get("anyOf")))
        if good != 1 if "oneOf" in schema else good < 1:
            found.append("%s fits %d of the choices" % (where, good))
    return found


class Case(test_hosted.Case):
    """Adds the local command, a probes file with a marker, and JUnit files."""

    def setUp(self):
        super().setUp()
        self.junit = os.path.join(self.dir, "junit.xml")

    def local(self, server, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = local_runtime.main(["--base-url", server.url, "--model", test_local_runtime.TAG,
                                       "--n", "3", "--out", self.out] + [str(a) for a in argv])
        self.text = out.getvalue()
        self.report = self.read(self.out) if os.path.exists(self.out) else None
        return code

    def other(self, shape, kind="reuses"):
        """A stand-in for a server other than Ollama's own API."""
        return test_local_servers.Case.serve(self, shape, kind)

    @staticmethod
    def options(shape):
        if shape == "ollama":
            return ["--runtime", "ollama-openai"]
        if shape in ("lemonade", "tabbyapi"):
            return ["--runtime", shape, "--model", test_local_servers.MODEL]
        return ["--runtime", "openai-compatible", "--model", test_local_servers.MODEL] + (
            ["--unload-call", "lmstudio"] if shape == "lmstudio" else [])

    def other_files(self):
        """A report of one command never replaces a report of the other."""
        self.out = os.path.join(self.dir, "local.json")
        self.junit = os.path.join(self.dir, "local.xml")

    def ollama(self, kind):
        server = test_second_test.FakeOllama(kind)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def probes(self, *ids):
        path = os.path.join(self.dir, "probes.jsonl")
        hosted.write_text(path, "".join(json.dumps({
            "id": name, "turn1": "First %s %d" % (PROMPT, i),
            "turn2": "Second %s %d" % (PROMPT, i)}) + "\n" for i, name in enumerate(ids)))
        return path

    def suite(self):
        """The one test suite of the JUnit file, checked for its form."""
        with open(self.junit, "rb") as fh:
            raw = fh.read()
        self.assertNotIn(b"\r", raw)
        root = ElementTree.fromstring(raw)
        self.assertEqual(root.tag, "testsuites")
        for node in root.iter():
            allowed, needed = (set(names.split()) for names in JUNIT[node.tag])
            self.assertLessEqual(needed, set(node.keys()))
            self.assertLessEqual(set(node.keys()), allowed, node.tag)
        self.assertEqual([child.tag for child in root], ["testsuite"])
        suite = root[0]
        cases = suite.findall("testcase")
        self.assertEqual([child.tag for child in suite], ["properties"] + ["testcase"] * len(cases))
        self.assertEqual(int(suite.get("tests")), len(cases))
        for name, tag in (("failures", "failure"), ("skipped", "skipped"), ("errors", "error")):
            self.assertEqual(int(suite.get(name)), len(suite.findall("testcase/" + tag)))
            if name != "skipped":       # the XSD has no such attribute on testsuites
                self.assertEqual(suite.get(name), root.get(name))
        # GitLab drops a second test with the same name, and reads the reason from the content.
        self.assertEqual(len({(c.get("classname"), c.get("name")) for c in cases}), len(cases))
        for child in suite.findall("testcase/*"):
            self.assertTrue(child.text.strip())
            self.assertTrue(child.get("message"))
        for node in [suite] + cases:
            if node.get("time") is not None:
                self.assertRegex(node.get("time"), r"^[0-9]+\.[0-9]{3}$")
        return suite

    @staticmethod
    def results(suite):
        return [case[0].tag if len(case) else "passed" for case in suite.findall("testcase")]

    @staticmethod
    def properties(suite):
        return {p.get("name"): p.get("value") for p in suite.findall("properties/property")}


class JUnitTest(Case):
    def test_hosted_outcomes(self):
        for kind, argv, code, expected in (
                ("same", [], 0, ["passed"] * 2), ("differs", [], 1, ["failure"] * 2),
                ("differs", ["--no-confirm"], 1, ["failure"] * 2),
                ("differs-once", [], 2, ["skipped"] * 2),
                ("misses-vary", [], 2, ["skipped"] * 2)):
            with self.subTest((kind, argv)), StandIn("anthropic", kind) as server:
                self.assertEqual(self.live(server, "--junit", self.junit, *argv), code)
                suite = self.suite()
                self.assertEqual(self.results(suite), expected)
                values, s = self.properties(suite), self.report["summary"]
                self.assertEqual(values["outcome"], self.report["outcome"])
                self.assertEqual(values["exit_code"], str(code))
                self.assertEqual(values["tool"] + " " + values["tool_version"],
                                 self.report["tool"])
                for key in ("probes_planned", "probes_valid", "probes_diverged", "probes_failed"):
                    self.assertEqual(values[key], str(s[key]))
                self.assertEqual(suite.find("testcase").get("classname"),
                                 "cachecheck.hosted.anthropic")
                self.assertEqual(suite.find("testcase").get("name"), "probe 1: register-1")
                text = read(self.junit)
                if kind == "differs":
                    self.assertIn("from character %d" % self.report["probes"][0][
                        "first_difference_char"], text)
                    self.assertEqual("A second test gave the same two answers" in text, not argv)
                if kind == "differs-once":
                    self.assertIn("seen once and was not confirmed. Second test: no difference",
                                  text)
                if kind == "misses-vary":
                    self.assertIn("Not valid: recompute path did not repeat", text)

    def test_every_planned_probe_has_a_case(self):
        with StandIn("anthropic", "differs") as server:
            server.answers = {2: "a", 5: "b"}                       # probe 1 is not valid
            server.scripted[7] = (200, {}, b"not json")             # probe 2 fails
            server.scripted[9] = test_hosted.error("anthropic", 401, "x", "No")   # probe 3 stops
            self.assertEqual(self.live(server, "--n", 5, "--junit", self.junit), 2)
            suite = self.suite()
            self.assertEqual(self.results(suite), ["skipped"] * 5)
            reasons = [n.text for n in suite.findall("testcase/skipped")]
            self.assertIn("Not valid", reasons[0])
            self.assertIn("A call of this probe failed", reasons[1])
            self.assertEqual(reasons[3:], ["Not run. The run stopped early."] * 2)

    def test_the_names_are_the_same_in_every_outcome(self):
        """A test history splits if the name of a case depends on the result."""
        path = self.probes("one", "two", "three")
        names = ["probe 1: one", "probe 2: two", "probe 3: three"]

        def found():
            return [c.get("name") for c in self.suite().findall("testcase")]

        def run(server, *argv):
            return self.command("--provider", "anthropic", "--base-url", server.url, "--key-env",
                                test_hosted.ENV, "--model", "m", "--probes", path, "--pause", 0,
                                "--out", self.out, "--junit", self.junit, "--yes", *argv)

        stop = {2: test_hosted.error("anthropic", 401, "x", "No")}
        for kind, scripted, code in (("same", {}, 0), ("differs", {}, 1), ("differs-once", {}, 2),
                                     ("same", stop, 2)):
            with self.subTest((kind, code)), StandIn("anthropic", kind) as server:
                server.scripted = scripted
                folder = os.path.join(self.dir, "calls-%s-%d" % (kind, len(scripted)))
                self.assertEqual(run(server, "--save", folder), code, self.text)
                self.assertEqual(found(), names)
                if scripted:
                    self.assertEqual(self.read(self.out)["summary"]["probes_not_run"], 2)
                self.offline("anthropic", folder, "--junit", self.junit)
                self.assertEqual(found(), names)
        # The first two outcomes, no verdict, each probe failed, and an early stop.
        for kind in ("reuses", "differs", "differs-once", "no-reuse", "fails", "no-signal"):
            for argv in ([], ["--no-preflight"]):
                with self.subTest((kind, argv)):
                    server = self.ollama("reuses" if kind == "fails" else kind)
                    if kind == "fails":
                        server.chat = lambda body: (500, {"error": "x"})
                    self.local(server, "--probes", path, "--junit", self.junit, *argv)
                    self.assertEqual(found(), names)

    def test_a_difference_without_a_verdict_is_no_failure(self):
        with StandIn("anthropic") as server:
            server.answers = {2: "no", 4: "yes", 5: "no", 6: "yes", 8: "a", 11: "b"}
            self.assertEqual(self.live(server, "--junit", self.junit), 2)
            self.assertEqual(self.results(self.suite()), ["skipped"] * 2)
            self.assertIn("the run has no verdict", read(self.junit))

    def test_a_run_without_a_verdict_has_no_passed_test(self):
        def reply(body, number):
            return dict(real(body, number), model="stand-in:0-2026010" + "12"[number > 6])
        with StandIn("anthropic") as server:
            real, server.reply = server.reply, reply
            self.assertEqual(self.live(server, "--junit", self.junit), 2)
            self.assertEqual(self.report["issues"], ["serving_identity_changed"])
            self.assertEqual(self.report["summary"]["probes_valid"], 2)
        suite = self.suite()
        self.assertEqual(self.results(suite), ["skipped"] * 2)
        self.assertEqual({n.text for n in suite.findall("testcase/skipped")}, {
            "The answers did not differ, but the run has no verdict. The reported model or server "
            "fingerprint changed during the run."})
        with StandIn("anthropic") as server:        # four valid probes, and one failed call
            server.scripted[8] = (200, {}, b"not json")
            self.assertEqual(self.live(server, "--n", 5, "--junit", self.junit), 2)
            self.assertEqual(self.report["summary"]["probes_valid"], 4)
        self.assertEqual(self.results(self.suite()), ["skipped"] * 5)

    def test_mixed_run_with_one_confirmed_probe(self):
        with StandIn("anthropic", "differs-once") as server:
            real = server.reply

            def reply(body, number):
                # The first prompt always differs on a hit, the second only at first.
                server.once = 99 if "warehouse 1." in json.dumps(body) else 2
                return real(body, number)
            server.reply = reply
            self.assertEqual(self.live(server, "--junit", self.junit), 1, self.text)
            self.assertEqual(self.results(self.suite()), ["failure", "skipped"])
            self.assertEqual(self.report["summary"]["probes_diverged"], 1)

    def test_offline_and_local(self):
        with StandIn("deepseek", "differs") as server:
            folder = os.path.join(self.dir, "calls")
            self.live(server, "--save", folder)
        self.assertEqual(self.offline("deepseek", folder, "--junit", self.junit), 1)
        suite = self.suite()
        self.assertEqual(self.results(suite), ["failure"] * 2)
        self.assertIsNone(suite.get("time"))        # the files do not say when a call was sent
        self.other_files()
        for kind, code, expected in (("reuses", 0, "passed"), ("differs", 1, "failure"),
                                     ("differs-once", 2, "skipped"), ("no-signal", 2, "skipped")):
            with self.subTest(kind):
                self.assertEqual(self.local(self.ollama(kind), "--junit", self.junit), code)
                suite = self.suite()
                self.assertEqual(self.results(suite), [expected] * 3)
                self.assertEqual(self.properties(suite)["outcome"], self.report["outcome"])
                self.assertEqual(self.properties(suite)["command"], "llm-cachecheck-local")
                if kind == "differs":
                    self.assertIn("A second test gave the same two answers", read(self.junit))
                if kind == "differs-once":
                    self.assertIn("seen once and was not confirmed. Second test: no difference",
                                  read(self.junit))
        # A run that stops at the first check says why in each case, and keeps the names.
        path = self.probes("one", "two")
        self.assertEqual(self.local(self.other("ollama", "no-signal"), "--n", 2, "--probes", path, "--junit",
                                    self.junit, "--runtime", "ollama-openai"), 2)
        cases = self.suite().findall("testcase")
        self.assertEqual([c.get("name") for c in cases], ["probe 1: one", "probe 2: two"])
        for case in cases:
            self.assertEqual(case.find("skipped").text, "Not run. The first check found that this "
                             "server cannot give a verdict, so the full run was not started (reuse "
                             "not reported).")
        server = self.ollama("reuses")
        server.cut_reply = 3
        self.assertEqual(self.local(server, "--junit", self.junit, "--no-preflight"), 2)
        self.assertEqual(self.results(self.suite()), ["skipped"] * 3)
        self.assertIn("but the run has no verdict. Only 2 of 3 probes were valid, and 80% are "
                      "needed.",
                      read(self.junit))
        self.assertIn("A request of this probe failed", read(self.junit))

    def test_hostile_and_equal_names(self):
        names = ['<x a="&">]]>', "same", "same", "a\u0001b\ud800\uffff", "caf\u00e9", "><"]
        path = self.probes(*names)
        with StandIn("anthropic") as server:
            self.assertEqual(self.live(server, "--probes", path, "--n", 6, "--prompt-tokens", 60),
                             2)       # --prompt-tokens is not for own probes
            args = ["--provider", "anthropic", "--base-url", server.url, "--key-env",
                    test_hosted.ENV, "--model", "m", "--probes", path, "--pause", 0, "--out",
                    self.out, "--junit", self.junit, "--yes"]
            self.assertEqual(self.command(*args), 0, self.text)
        found = [c.get("name") for c in self.suite().findall("testcase")]
        self.assertEqual(found, ["probe 1: " + names[0], "probe 2: same", "probe 3: same",
                                 "probe 4: a?b??", "probe 5: caf\u00e9", "probe 6: ><"])

    def test_no_text_and_no_key(self):
        path = self.probes("one", "two")
        for kind in ("differs", "same", "hits-vary"):
            for broken in (False, True):
                with self.subTest((kind, broken)), StandIn("anthropic", kind) as server:
                    server.answer = ANSWER + " and the check is done " + KEY
                    if broken:
                        server.scripted["all"] = test_hosted.error(
                            "anthropic", 400, "x", "Bad text: %s %s" % (PROMPT, KEY))
                    self.command("--provider", "anthropic", "--base-url", server.url, "--key-env",
                                 test_hosted.ENV, "--model", "m", "--probes", path, "--pause", 0,
                                 "--out", self.out, "--junit", self.junit, "--yes")
                    self.suite()
                    for word in (PROMPT, ANSWER, KEY[:12], KEY[-12:], "PLANTED"):
                        self.assertNotIn(word, read(self.junit))
        server = self.ollama("differs")
        self.other_files()
        self.assertEqual(self.local(server, "--n", 2, "--probes", path, "--junit", self.junit), 1)
        for word in ("PLANTED", "words ok", "changed"):
            self.assertNotIn(word, read(self.junit))

    def test_a_message_of_the_provider_is_never_in_the_junit_file(self):
        """The rule of reference/CI.md: the other files can hold it, unless --no-text is given."""
        path, summary = self.probes("one", "two"), os.path.join(self.dir, "report.md")
        for argv, there in (([], True), (["--no-text"], False)):
            with self.subTest(argv), StandIn("anthropic") as server:
                server.scripted["all"] = test_hosted.error("anthropic", 400, "x",
                                                           "Bad text: '%s'" % PROMPT)
                self.assertEqual(self.command(
                    "--provider", "anthropic", "--base-url", server.url, "--key-env",
                    test_hosted.ENV, "--model", "m", "--probes", path, "--pause", 0, "--out",
                    self.out, "--junit", self.junit, "--yes", *argv), 2)
                self.suite()
                self.assertNotIn(PROMPT, read(self.junit))
                for text in (self.text, read(self.out), read(summary)):
                    self.assertEqual(PROMPT in text, there)

    def test_files_must_differ_and_be_writable(self):
        for argv in (["--junit", self.out], ["--junit", os.path.join(self.dir, "report.md")]):
            self.assertEqual(self.command("--provider", "anthropic", "--model", "m", "--dry-run",
                                          "--out", self.out, *argv), 2)
            self.assertIn("need different files", self.text)
        blocker = os.path.join(self.dir, "file")
        hosted.write_text(blocker, "x")
        with StandIn("anthropic") as server:
            self.assertEqual(self.live(server, "--junit", os.path.join(blocker, "j.xml")), 2)
            self.assertEqual(server.connections, 0)


class LocalFilesTest(Case):
    def test_no_text(self):
        path = self.probes("one", "two")
        server, summary = self.ollama("differs"), os.path.join(self.dir, "report.md")
        self.assertEqual(self.local(server, "--n", 2, "--probes", path, "--no-text", "--markdown",
                                    summary), 1)
        for word in ("PLANTED", "words ok", "changed"):
            self.assertNotIn(word, self.text + read(self.out) + read(summary))
        self.assertIn("It holds no answer text", self.text)
        warm, cold = (self.report["probes"][0][k][0] for k in ("cache_path", "recompute_path"))
        self.assertNotEqual(warm["answer_sha256"], cold["answer_sha256"])
        self.assertIn("**divergence** (exit 1)", read(summary))
        self.assertRegex(read(summary), r"\| one \| different \| (\d+), \1 \| 0, 0 \| "
                                        r"first difference at character")
        self.assertRegex(read(summary), r"\| one \| confirmed \| (\d+), \1 \| 0, 0 \|")
        self.assertIn("| Second test | 2 of 2 probes that differed were confirmed |",
                      read(summary))
        self.assertEqual(self.local(self.ollama("differs-once"), "--n", 2, "--probes", path,
                                    "--markdown", summary), 2)
        self.assertIn("A difference was seen once and did not come back.", read(summary))
        self.assertIn("| one | different once, not confirmed |", read(summary))
        self.assertIn("| one | no difference |", read(summary))
        self.assertEqual(self.local(server, "--n", 2, "--probes", path), 1)
        self.assertIn("changed", read(self.out))        # the default keeps every answer

    def test_an_error_of_the_server_that_repeats_the_prompt(self):
        path, server = self.probes("one", "two"), self.other("ollama")
        server.chat = lambda body: (500, {"error": "cannot read " + PROMPT})
        for more, there in ((["--no-text"], False), ([], True)):
            argv = more + ["--runtime", "ollama-openai"]
            self.assertEqual(self.local(server, "--n", 2, "--probes", path, *argv), 2)
            self.assertIn("   HTTP 500", self.text)
            self.assertEqual(PROMPT in self.text + read(self.out), there)
            self.assertEqual(self.report["preflight"]["problem"], "request_failed")
            self.assertEqual(self.report["probes"] + self.report["failed_probes"], [])
            self.assertEqual(self.local(server, "--n", 2, "--probes", path, "--no-preflight",
                                        *argv), 2)
            self.assertIn("request failed: HTTP 500", self.text)
            self.assertEqual(PROMPT in self.text, there)
        self.assertEqual(self.report["failed_probes"], [{"probe": 1, "probe_id": "one"},
                                                        {"probe": 2, "probe_id": "two"}])


class SchemaTest(Case):
    def schema(self, name):
        return json.loads(read(os.path.join(CI, name + "-report.schema.json")))

    def test_hosted_reports(self):
        schema, seen = self.schema("hosted"), set()
        for shape in test_hosted.SHAPES:
            for kind in test_hosted.KINDS:
                with self.subTest((shape, kind)), StandIn(shape, kind) as server:
                    folder = os.path.join(self.dir, shape + kind)
                    self.live(server, "--save", folder)
                    self.assertEqual(problems(self.report, schema), [])
                    seen.add(self.report["outcome"])
                    self.offline(shape, folder, "--no-text")
                    self.assertEqual(problems(self.report, schema), [])
        self.assertEqual(len(seen), 3)
        for scripted, argv in (({2: test_hosted.error("anthropic", 401, "x", "No")}, []),
                               ({2: (200, {}, b"{}")}, []), ({}, ["--no-confirm"]),
                               ({14: (200, {}, b"{}")}, []),
                               ({14: test_hosted.error("anthropic", 401, "x", "No")}, [])):
            with self.subTest((scripted, argv)), StandIn("anthropic", "differs") as server:
                server.scripted = scripted
                self.live(server, *argv)
                self.assertEqual(problems(self.report, schema), [])

    def test_local_reports(self):
        schema = self.schema("local")
        for kind in test_second_test.KINDS:
            for argv in ([], ["--no-text"], ["--no-preflight"], ["--no-confirm"]):
                with self.subTest((kind, argv)):
                    self.local(self.ollama(kind), *argv)
                    self.assertEqual(problems(self.report, schema), [])
        for cut in (3, 14):         # in the first test, and in the second test of probe 2
            server = self.ollama("differs")
            server.cut_reply = cut
            self.local(server, "--n", 2, "--no-preflight")
            self.assertEqual(problems(self.report, schema), [])
            if cut == 14:
                self.assertEqual(self.report["probes"][0]["second_test"]["status"], "failed")
        good = self.report
        for change in ({"confirm": None}, {"reason": 1}, {"preflight": {}}, {"settings": {}},
                       {"extra": 1}, {"verdict": "fine"}):
            with self.subTest(change):
                self.assertNotEqual(problems(dict(good, **change), schema), [])

    def test_local_reports_of_other_servers(self):
        schema, seen, checks = self.schema("local"), set(), set()
        for shape in test_local_servers.SHAPES:
            for kind in test_local_servers.KINDS if shape != "ollama" else (
                    test_second_test.KINDS):
                with self.subTest((shape, kind)):
                    server = self.other(shape, kind)
                    for argv in ([], ["--no-text", "--no-preflight", "--extra-body", '{"x": 1}']):
                        self.local(server, *(self.options(shape) + argv + ["--n", 1]))
                        self.assertEqual(problems(self.report, schema), [])
                        seen.add(self.report["verdict"])
                        checks.add((self.report["preflight"] or {}).get("outcome"))
        self.assertEqual(checks, {None, "yes", "no", "not clear"})
        self.assertLessEqual({
            "divergence", "no_difference_detected", "no_verdict_difference_not_confirmed",
            "no_verdict_first_check_failed", "no_verdict_no_cold_path", "no_verdict_setup_changed",
            "no_verdict_reuse_not_reported", "no_verdict_too_few_valid_probes"}, seen)

    def test_a_wrong_report_is_found(self):
        with StandIn("anthropic", "differs") as server:
            self.live(server)
        good, schema = self.report, self.schema("hosted")
        for change in ({"schema_version": 2}, {"outcome": "fine"}, {"exit_code": 0},
                       {"exit_code": "1"}, {"confirm": None}, {"summary": {}}, {"date_utc": "now"},
                       {"repeats": 9}, {"probes": [{}]}, {"issues": ["new"]}, {"extra": 1}):
            with self.subTest(change):
                self.assertNotEqual(problems(dict(good, **change), schema), [])
        self.assertEqual(problems(good, schema), [])

    def test_both_commands_use_the_same_names(self):
        with StandIn("anthropic", "differs") as server:
            self.live(server)
        one = self.report
        self.local(self.ollama("differs"))
        for report in (one, self.report):
            self.assertRegex(report["schema"], "^llm-cachecheck-(hosted|local)-report$")
            self.assertEqual((report["schema_version"], report["outcome"], report["exit_code"]),
                             (1, "divergence", 1))
            for key in ("probes_planned", "probes_valid", "probes_diverged", "probes_failed",
                        "probes_truncated"):
                self.assertIs(type(report["summary"][key]), int)


class ActionTest(Case):
    """The driver of the action, started from action.yml as a runner starts it."""

    def setUp(self):
        super().setUp()
        self.script = load("run_action_locally")
        self.env = dict(os.environ, RUNNER_TEMP=self.dir, ANTHROPIC_API_KEY=KEY)

    def act(self, **given):
        given = {k.replace("_", "-"): str(v) for k, v in given.items()}
        code, self.log, self.outputs, self.summary = self.script.run(given, self.env)
        self.shown = self.log + self.summary + json.dumps(self.outputs)
        return code

    def hosted(self, server, **more):
        return self.act(**dict(dict(mode="hosted", provider="anthropic", model="m", n=2,
                                    base_url=server.url, args="--pause 0 --prompt-tokens 60"),
                               **more))

    def check(self, outcome, code, probes, valid, differing):
        self.assertEqual({k: self.outputs[k] for k in ("outcome", "exit-code", "probes", "valid",
                                                       "differing")},
                         {"outcome": outcome, "exit-code": str(code), "probes": str(probes),
                          "valid": str(valid), "differing": str(differing)}, self.log)
        self.assertIn("(exit %d)" % code, self.summary)
        self.assertEqual(self.read(self.outputs["report"])["outcome"], outcome)
        self.assertEqual(self.summary.count("Method: "), 1)
        self.junit = self.outputs["junit"]
        self.assertEqual(self.properties(self.suite())["outcome"], outcome)

    def test_hosted_mode(self):
        with StandIn("anthropic") as server:
            self.assertEqual(self.hosted(server), 0, self.log)
            self.check("no_difference_detected", 0, 2, 2, 0)
            self.assertEqual(len(server.requests), 2 * 8)       # three misses and three hits
            self.assertNotIn("::warning", self.log)
            self.assertEqual(self.hosted(server, repeats=2, confirm="false"), 0)
            self.assertIn("second test: off", self.log)
            self.assertEqual(self.hosted(server, max_calls=5), 0)
            self.assertEqual(self.outputs, {"outcome": "inconclusive", "exit-code": "2"})
            self.assertIn("The command wrote no report", self.summary)
            self.assertIn("The plan does not fit the limits", self.log)
        with StandIn("anthropic", "differs") as server:
            self.assertEqual(self.hosted(server), 1)
            self.check("divergence", 1, 2, 2, 2)
            self.assertIn("\n::error title=CacheCheck::2 of 2 valid probes", self.log)
            self.assertEqual(self.hosted(server, fail_on="never"), 0)
            self.check("divergence", 1, 2, 2, 2)
            self.assertIn("\n::warning title=CacheCheck::2 of 2 valid probes", self.log)

    def test_no_verdict_is_never_silent(self):
        for kind in ("differs-once", "misses-vary", "no-usage"):
            for fail_on in ("divergence", "never"):
                with self.subTest((kind, fail_on)), StandIn("anthropic", kind) as server:
                    server.once = 3
                    self.assertEqual(self.hosted(server, fail_on=fail_on), 0)
                    self.assertEqual("did not come back" in self.summary, kind == "differs-once")
                    self.assertEqual(self.outputs["outcome"], "inconclusive")
                    self.assertEqual(self.outputs["exit-code"], "2")
                    self.assertTrue(self.summary.startswith("> **Warning: no verdict.**"))
                    self.assertIn("\n::warning title=CacheCheck::No verdict (exit 2)", self.log)
        for args in ("--dry-run", "--version", "--no-such-option"):
            with self.subTest(args), StandIn("anthropic") as server:
                self.assertEqual(self.hosted(server, args=args), 0)
                self.assertEqual(self.outputs, {"outcome": "inconclusive", "exit-code": "2"})
                self.assertIn("**Warning: no verdict.**", self.summary)
                self.assertEqual(server.connections, 0)
        del self.env["ANTHROPIC_API_KEY"]       # a pull request from a fork
        with StandIn("anthropic") as server:
            self.assertEqual(self.hosted(server), 0)
            self.assertIn("ANTHROPIC_API_KEY is not set", self.log)
            self.assertEqual(self.outputs["outcome"], "inconclusive")
            self.assertEqual(server.connections, 0)

    def test_the_strict_value(self):
        """It fails the step on exit 2 too, and changes nothing else."""
        strict = "divergence-or-no-verdict"
        for kind, code in (("same", 0), ("differs", 1), ("differs-once", 2), ("misses-vary", 2)):
            with self.subTest(kind), StandIn("anthropic", kind) as server:
                server.once = 3
                self.assertEqual(self.hosted(server, fail_on=strict), code)
                self.assertEqual(self.outputs["exit-code"], str(code))
                self.assertEqual("\n::error title=CacheCheck::No verdict (exit 2)" in self.log,
                                 code == 2)
                self.assertEqual("\n::error title=CacheCheck::2 of 2 valid" in self.log, code == 1)
                self.assertNotIn("::warning", self.log)
                self.assertEqual("**Warning: no verdict.**" in self.summary, code == 2)
        with StandIn("anthropic") as server:        # no report at all
            self.assertEqual(self.hosted(server, args="--dry-run", fail_on=strict), 2)
            self.assertIn("::error title=CacheCheck::No verdict", self.log)
        for kind, code in (("reuses", 0), ("differs", 1), ("differs-once", 2), ("no-signal", 2)):
            with self.subTest(kind):
                self.assertEqual(self.act(mode="local", model=test_local_runtime.TAG, n=1,
                                          fail_on=strict, base_url=self.ollama(kind).url), code)

    def test_a_provider_without_a_provable_miss_needs_two_repeats(self):
        """As action.yml and reference/CI.md say."""
        for given in (dict(provider="gemini"), dict(provider="compatible"),
                      dict(provider="bedrock", model="amazon.nova-pro-v1:0")):
            with self.subTest(given), StandIn(given["provider"]) as server:
                given = dict(given, key_env="ANTHROPIC_API_KEY")
                self.assertEqual(self.hosted(server, **given), 0)
                self.assertIn("--repeats above 2 is not possible here", self.log)
                self.assertNotIn("report", self.outputs)
                self.assertEqual(self.hosted(server, repeats=2, **given), 0)
                self.check("inconclusive", 2, 2, 0, 0)

    def test_offline_mode_needs_no_key(self):
        for kind, code, outcome in (("same", 0, "no_difference_detected"),
                                    ("differs", 1, "divergence")):
            with self.subTest(kind):
                folder = os.path.join(self.dir, "calls " + kind)
                with StandIn("anthropic", kind) as server:
                    self.live(server, "--save", folder)
                self.env.pop("ANTHROPIC_API_KEY", None)
                self.assertEqual(self.act(mode="offline", provider="anthropic", responses=folder),
                                 code, self.log)
                self.check(outcome, code, 2, 2, 2 * code)

    def test_local_mode(self):
        for kind, code, outcome, valid in (("reuses", 0, "no_difference_detected", 2),
                                           ("differs", 1, "divergence", 2),
                                           ("no-signal", 2, "inconclusive", 0)):
            with self.subTest(kind):
                result = self.act(mode="local", model=test_local_runtime.TAG, n=2,
                                  base_url=self.ollama(kind).url)
                self.assertEqual(result, code % 2, self.log)
                self.check(outcome, code, 2, valid, 2 * (code % 2))
                self.assertEqual("::warning" in self.log, code == 2)
        server = self.ollama("differs-once")
        given = dict(mode="local", model=test_local_runtime.TAG, n=1, base_url=server.url)
        self.assertEqual(self.act(confirm="false", preflight="false", **given), 1)
        self.assertEqual(len(server.bodies), 6)
        self.assertEqual(self.read(self.outputs["report"])["preflight"], None)

    def test_local_mode_with_other_servers(self):
        for shape, given in (("lemonade", dict(runtime="lemonade")),
                             ("tabbyapi", dict(runtime="tabbyapi")),
                             ("ollama", dict(runtime="ollama-openai")),
                             ("lemonade", dict(runtime="openai-compatible",
                                               unload_call="lemonade"))):
            for kind, code in (("reuses", 0), ("differs", 1)):
                with self.subTest((given, kind)):
                    server = self.other(shape, kind)
                    server.key = KEY
                    self.assertEqual(self.act(
                        mode="local", base_url=server.url, n=2, key_env="ANTHROPIC_API_KEY",
                        model=test_local_runtime.TAG if shape == "ollama" else
                        test_local_servers.MODEL, **given), code, self.log)
                    self.check("divergence" if code else "no_difference_detected", code, 2, 2,
                               2 * code)

    def test_the_action_never_starts_a_cold_command(self):
        """Not as an input, and not through args, also if the option is shortened."""
        self.assertNotIn("cold", " ".join(self.script.read_action()[0]))
        path = os.path.join(self.dir, "started")
        server = self.other("plain")
        for option in ("--cold-command", "--cold-com", "--cold-command="):
            with self.subTest(option):
                args = "%s%s\"touch '%s'\"" % (option, "" if option[-1] == "=" else " ", path)
                self.assertEqual(self.act(mode="local", runtime="openai-compatible", model="m",
                                          base_url=server.url, args=args), 0)
                self.assertIn("--cold-command is switched off here", self.log)
                self.assertEqual(self.outputs, {"outcome": "inconclusive", "exit-code": "2"})
                self.assertFalse(os.path.exists(path))
                self.assertEqual(server.paths, [])

    def test_inputs_of_the_local_mode_reach_no_shell(self):
        path = os.path.join(self.dir, "started")
        bad = "x'; touch '%s'; $(touch '%s') `touch '%s'` #" % (path, path, path)
        for name in ("runtime", "unload_call", "key_env", "model", "base_url", "probes", "n",
                     "preflight", "confirm"):
            with self.subTest(name):
                given = dict(mode="local", runtime="lemonade", model="m", base_url="http://127.0.0.1:9")
                self.assertIn(self.act(**dict(given, **{name: bad})), (0, 2))
                self.assertEqual(self.outputs["outcome"], "inconclusive")
                self.assertFalse(os.path.exists(path))

    def test_no_key_and_no_text_anywhere(self):
        path = self.probes("one", "two")
        for kind in ("differs", "hits-vary"):
            for broken in (False, True):
                with self.subTest((kind, broken)), StandIn("anthropic", kind) as server:
                    server.answer = ANSWER + " and the check is done " + KEY
                    if broken:
                        server.scripted["all"] = test_hosted.error(
                            "anthropic", 400, "x", "Bad text: %s %s" % (PROMPT, KEY))
                    self.hosted(server, probes=path, args="--pause 0")
                    self.assertGreater(len(server.requests), 0)
                    self.assertIn(PROMPT, json.dumps(server.requests))
                    files = [read(p) for p in glob.glob(os.path.join(self.dir, "cachecheck-*",
                                                                     "*"))]
                    self.assertTrue(files)
                    for text in [self.shown] + files:
                        for word in ("PLANTED", KEY[:12], KEY[-12:]):
                            self.assertNotIn(word, text)
        for change in (None, lambda body: (500, {"error": "cannot read " + PROMPT})):
            server = self.ollama("differs")
            server.chat = change or server.chat
            self.act(mode="local", model=test_local_runtime.TAG, n=2, base_url=server.url,
                     probes=path)
            for word in ("PLANTED", "words ok"):
                self.assertNotIn(word, self.shown)
        for kind in ("differs", "differs-once", "no-signal", "error", "wrong key"):
            with self.subTest(kind):
                shutil.rmtree(self.dir)
                os.mkdir(self.dir)
                path = self.probes("one", "two")
                server = self.other("lemonade", kind if kind in test_local_servers.KINDS else
                                    "reuses")
                server.key = "another-key-0000" if kind == "wrong key" else KEY
                if kind == "error":
                    server.chat = lambda body: (500, {"error": PROMPT + KEY})
                self.act(mode="local", runtime="lemonade", model=test_local_servers.MODEL, n=2,
                         base_url=server.url, key_env="ANTHROPIC_API_KEY", probes=path)
                self.assertEqual(set(server.keys), {"Bearer " + KEY})
                for text in [self.shown] + [read(p) for p in glob.glob(
                        os.path.join(self.dir, "cachecheck-*", "*"))]:
                    for word in ("PLANTED", "words ok", KEY[:12], KEY[-12:]):
                        self.assertNotIn(word, text)

    def test_no_folder_names_in_the_summary(self):
        """A model name can be a path, and an error of the system names a file."""
        path, folder = "/srv/planted/files/m.gguf", os.path.join(self.dir, "planted-calls")
        for model, named in (("m.gguf", path), (path, path)):
            with self.subTest(model), StandIn("compatible", "differs") as server:
                server.patch = {"model": named}
                self.assertEqual(self.hosted(
                    server, provider="compatible", model=model, key_env="ANTHROPIC_API_KEY",
                    isolation_field=test_hosted.FIREWORKS), 1, self.log)
                self.assertEqual(server.requests[0][2]["model"], model)
                self.assertIn("| Model | m.gguf |", self.summary)
                self.check_no_folder(self.shown)
        with StandIn("anthropic") as server:
            test_hosted.lose_folder(server, folder)
            self.assertEqual(self.hosted(server, args="--pause 0 --prompt-tokens 60 --save '%s'"
                                         % folder), 0)
            self.assertRegex(self.summary, r"\| Stopped \| cannot save a call: [A-Z][a-z ]+ \|")
            # The last lines of the log say where the calls are, in the words of the input.
            self.check_no_folder(self.shown.replace("are in %s. They" % folder, ""))

    def check_no_folder(self, text):
        for text in [text] + [read(self.outputs[k]) for k in ("report", "markdown", "junit")]:
            self.assertNotIn("planted", text)

    def test_args_cannot_turn_the_text_on_or_move_the_files(self):
        other = os.path.join(self.dir, "other.json")
        with StandIn("anthropic", "differs") as server:
            self.assertEqual(self.hosted(server, args="--pause 0 --prompt-tokens 60 --out '%s'"
                                         % other.replace("\\", "/")), 1)
        self.assertFalse(os.path.exists(other))
        self.assertTrue(os.path.exists(self.outputs["report"]))

    def test_wrong_inputs_fail_the_step(self):
        good = dict(mode="hosted", provider="anthropic", model="m")
        for change, words in ((dict(mode="live"), "mode must be"), (dict(model=""), "needs the"),
                              (dict(fail_on="always"), "fail-on must be"),
                              (dict(confirm="yes"), "confirm must be"),
                              (dict(preflight="true"), "does not use the input preflight"),
                              (dict(runtime="lemonade"), "does not use the input runtime"),
                              (dict(mode="local", preflight="1", provider=""), "preflight must be"),
                              (dict(responses="x"), "does not use the input responses"),
                              (dict(args="'open"), "a quote that is not closed")):
            with self.subTest(change):
                self.assertEqual(self.act(**dict(good, **change)), 2)
                self.assertIn("::error title=CacheCheck::The inputs are wrong", self.log)
                self.assertIn(words, self.log)
                self.assertIn(words, self.summary)
                self.assertEqual(self.outputs, {"outcome": "inconclusive", "exit-code": "2"})
        with self.assertRaises(ValueError):
            self.act(api_key="x", **good)

    def test_an_error_of_the_driver_is_no_divergence(self):
        self.env["RUNNER_TEMP"] = os.path.join(self.dir, "absent")
        self.assertEqual(self.act(mode="hosted", provider="anthropic", model="m"), 2)
        self.assertIn("The action failed: FileNotFoundError. No verdict", self.log)
        self.assertEqual(self.outputs["outcome"], "inconclusive")

    def test_the_log_cannot_start_a_workflow_command(self):
        with StandIn("anthropic") as server:
            self.hosted(server)
        lines = self.log.splitlines()
        token = re.fullmatch(r"::stop-commands::([0-9a-f]{32})", lines[0]).group(1)
        end = lines.index("::%s::" % token)
        self.assertIn("outcome: no_difference_detected (exit 0)", "\n".join(lines[1:end]))
        self.assertFalse([x for x in lines[1:end] if x.startswith("::")])

    def test_the_action_file(self):
        text = read(os.path.join(HERE, "action", "action.yml"))
        defaults, required, env, outputs = self.script.read_action()
        self.assertEqual(required, ["mode"])
        self.assertEqual(sorted(env.values()), sorted(defaults))
        driver = read(os.path.join(HERE, "action", "run.py"))
        used = set(self.driver().INPUTS) | {"mode", "args", "fail-on"}
        self.assertEqual(set(defaults), used)
        for name, key in env.items():
            self.assertEqual(name, "CACHECHECK_INPUT_" + key.upper().replace("-", "_"))
        # An expression in a script could run code from an input. All of them are in env.
        script = text[text.index("      run: |"):]
        self.assertNotIn("${{", script)
        for name in outputs:
            self.assertIn("value: ${{ steps.check.outputs.%s }}" % name, text)
        self.assertNotIn("key", " ".join(defaults).replace("key-env", ""))
        self.assertNotIn("sys.argv", driver)

    @staticmethod
    def driver():
        spec = importlib.util.spec_from_file_location("run", os.path.join(HERE, "action",
                                                                          "run.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_other_actions_are_pinned(self):
        found = 0
        for path in glob.glob(os.path.join(CI, "*.yml")) + [os.path.join(HERE, "action",
                                                                         "action.yml")]:
            for action, ref in re.findall(r"uses: ([^@\s]+)@(\S+)", read(path)):
                if action == "aditi-p31/cache-divergence-study/cachecheck/action":
                    self.assertEqual(ref, "cachecheck-v" + cachecheck.__version__)
                else:
                    self.assertTrue(PIN.fullmatch(ref), (path, action))
                    found += 1
        self.assertGreater(found, 1)

    def test_the_script_as_a_command(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.dict(os.environ, self.env, clear=True):
            code = self.script.main(["--stand-in", "differs", "mode=hosted", "provider=anthropic",
                                     "model=made-up", "n=1", "repeats=2"])
            local = self.script.main(["--stand-in", "reuses", "mode=local", "model=x", "n=1"])
            for given in (["runtime=lemonade"], ["runtime=ollama-openai"], ["runtime=tabbyapi"],
                          ["runtime=openai-compatible", "unload-call=tabbyapi"]):
                self.assertEqual(self.script.main(["--stand-in", "differs-once", "mode=local",
                                                   "model=x", "n=1",
                                                   "fail-on=divergence-or-no-verdict"] + given), 2)
        self.assertEqual((code, local), (1, 0))
        self.assertIn("outcome=divergence", out.getvalue())
        self.assertIn("---- the step exits 1", out.getvalue())


@unittest.skipUnless(os.name == "posix", "the examples need a POSIX shell")
class ExampleTest(Case):
    """Each example with the command from this folder in place of the installed one."""

    def setUp(self):
        super().setUp()
        place = os.path.join(self.dir, "bin")
        self.work = os.path.join(self.dir, "work")
        os.makedirs(place)
        os.makedirs(self.work)
        for name, script in (("hosted", "hosted.py"), ("local", "local_runtime.py")):
            command = os.path.join(place, "llm-cachecheck-" + name)
            hosted.write_text(command, '#!/bin/sh\nexec "%s" -B "%s" "$@"\n' % (
                sys.executable, os.path.join(HERE, script)))
            os.chmod(command, 0o755)
        self.env = dict(os.environ, PATH=place + os.pathsep + os.environ["PATH"],
                        ANTHROPIC_API_KEY=KEY, PYTHONDONTWRITEBYTECODE="1")

    def start(self, argv, **more):
        done = subprocess.run(argv, cwd=self.work, env=dict(self.env, **more),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.text = done.stdout.decode("utf-8")
        for word in (KEY[:12], KEY[-12:]):
            self.assertNotIn(word, self.text)
        return done.returncode

    def saved(self, kind):
        """tests/cachecheck-calls in the work folder, made by --save."""
        folder = os.path.join(self.work, "tests", "cachecheck-calls")
        shutil.rmtree(folder, ignore_errors=True)
        with StandIn("anthropic", kind) as server:
            self.live(server, "--save", folder)
        return "tests/cachecheck-calls"

    def test_shell_gate(self):
        gate = ["sh", os.path.join(CI, "gate.sh")]
        for kind, code, strict in (("same", 0, 0), ("differs", 1, 1), ("differs-once", 0, 2)):
            with self.subTest(kind), StandIn("anthropic", kind) as server:
                live = ["--provider", "anthropic", "--model", "MODEL", "--n", "5", "--repeats",
                        "3", "--max-calls", "80", "--yes", "--base-url", server.url, "--pause",
                        "0"]
                server.once = 3
                self.assertEqual(self.start(gate + live), code, self.text)
                self.assertEqual("A difference was seen once and did not come back" in self.text,
                                 strict == 2)
                server.hits.clear()
                self.assertEqual(self.start(gate + live, CACHECHECK_STRICT="1"), strict)
                self.assertEqual("WARNING: CacheCheck gave no verdict" in self.text, strict == 2)
                self.junit = os.path.join(self.work, "cachecheck-junit.xml")
                self.assertEqual(len(self.results(self.suite())), 5)
                self.assertIn("calls: 40 ", self.text)
                folder = self.saved(kind)
                self.assertEqual(self.start(gate + ["--provider", "anthropic",
                                                    "--from-responses", folder]), code)
        self.assertEqual(self.start(gate, PATH="/usr/bin:/bin"), 127)
        self.assertIn("CacheCheck did not run", self.text)
        # Old files must not stand for a run that wrote none.
        self.assertEqual(self.start(gate + ["--provider", "anthropic", "--from-responses", "no"]),
                         0)
        self.assertIn("WARNING", self.text)
        self.assertFalse(os.path.exists(self.junit))

    def test_shell_gate_with_a_server_of_your_own(self):
        """The commands of reference/CI.md: a restart script, a key, the strict gate and a JUnit file."""
        path = self.probes("one", "two")
        script = os.path.join(self.work, "restart.sh")
        for kind, code in (("reuses", 0), ("differs", 1), ("differs-once", 2), ("no-signal", 2)):
            with self.subTest(kind):
                server = self.other("plain", kind)
                server.key = KEY
                hosted.write_text(script, "echo '%s'\nexec '%s' -c \"%s\" %s\n" % (
                    KEY, sys.executable, test_local_servers.RESTART, server.url))
                self.assertEqual(self.start([
                    "sh", os.path.join(CI, "gate.sh"), "--runtime", "openai-compatible",
                    "--base-url", server.url, "--model", test_local_servers.MODEL, "--key-env",
                    "ANTHROPIC_API_KEY", "--cold-command", "sh restart.sh", "--probes", path,
                    "--n", "2"], CACHECHECK_COMMAND="llm-cachecheck-local", CACHECHECK_STRICT="1"),
                    code, self.text)
                self.junit = os.path.join(self.work, "cachecheck-junit.xml")
                self.assertEqual(self.results(self.suite()), [
                    ["passed", "failure", "skipped"][code]] * 2)
                self.assertGreater(server.restarts, 1)
                for text in [self.text] + [read(os.path.join(self.work, "cachecheck" + end))
                                           for end in (".json", ".md", "-junit.xml")]:
                    for word in ("PLANTED", "words ok", KEY[:12], "restart.sh"):
                        self.assertNotIn(word, text)

    def test_shell_gate_keeps_every_file_that_is_there(self):
        """A file of the user and an earlier report get another name, whatever the run does."""
        names = ("cachecheck.json", "cachecheck.md", "cachecheck-junit.xml")
        gate = ["sh", os.path.join(CI, "gate.sh"), "--provider", "anthropic"]

        def here(end=""):
            return {name: sorted(read(p) for p in glob.glob(os.path.join(self.work, name + end)))
                    for name in names}

        nothing, mine = {name: [] for name in names}, {name: ["my " + name] for name in names}
        for argv, code in ((["--nonsense"], 0), (["--model", "m", "--dry-run"], 2),
                           (["--model", "m", "--dry-run", "--probes", names[0]], 0)):
            with self.subTest(argv):
                shutil.rmtree(self.work)
                os.makedirs(self.work)
                for name in names:
                    hosted.write_text(os.path.join(self.work, name), "my " + name)
                self.assertEqual(self.start(gate + argv), code, self.text)
                self.assertEqual((here(), here(".*.old")), (nothing, mine))
                for name in names:
                    self.assertRegex(self.text, r"The earlier file %s was kept as %s\.[0-9TZ-]+\.[0-9]+"
                                                r"\.old\.\n" % ((re.escape(name),) * 2))
        shutil.rmtree(self.work)
        os.makedirs(self.work)
        check = gate + ["--from-responses", self.saved("same")]
        self.assertEqual(self.start(check), 0, self.text)
        self.assertNotIn("The earlier file", self.text)
        report = here()
        self.assertEqual(self.start(gate + ["--model", "m", "--dry-run"]), 2)
        self.assertEqual((here(), here(".*.old")), (nothing, report))
        self.assertEqual([self.start(check), self.start(check)], [0, 0])
        self.assertEqual({len(found) for found in here(".*.old").values()}, {2})
        report = here()
        hosted.write_text(os.path.join(self.dir, "bin", "mv"), "#!/bin/sh\nexit 1\n")
        os.chmod(os.path.join(self.dir, "bin", "mv"), 0o755)
        self.assertEqual(self.start(check), 2)
        self.assertIn("CacheCheck checked nothing: cachecheck.json is in the way", self.text)
        self.assertEqual(here(), report)

    # Commands that end with 0 or 1 but check nothing.
    NOTHING = ("--dry-run", "--version", "--help")
    BROKEN = '#!/bin/sh\necho "ModuleNotFoundError: No module named x" >&2\nexit 1\n'

    def test_shell_gate_without_a_report(self):
        gate = ["sh", os.path.join(CI, "gate.sh"), "--provider", "anthropic", "--model", "m"]
        for option in self.NOTHING:
            with self.subTest(option):
                hosted.write_text(os.path.join(self.work, "cachecheck.json"), "{}")    # an old one
                self.assertEqual(self.start(gate + [option]), 2, self.text)
                self.assertIn("checked nothing: the command ended with exit 0", self.text)
                self.assertNotIn("no difference in these probes", self.text)
        hosted.write_text(os.path.join(self.dir, "bin", "llm-cachecheck-hosted"), self.BROKEN)
        self.assertEqual(self.start(gate), 2)
        self.assertIn("checked nothing: the command ended with exit 1", self.text)
        self.assertNotIn("another answer", self.text)

    def test_gitlab_job(self):
        text = read(os.path.join(CI, "gitlab-ci.yml"))
        lines = re.findall(r"^    - (.*)$", text[text.index("script:"):text.index("allow_f")], re.M)
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].endswith(" llm-cachecheck==" + cachecheck.__version__), lines[0])
        for kind, code in (("same", 0), ("differs", 1), ("differs-once", 2)):
            with self.subTest(kind), StandIn("anthropic", kind) as server:
                server.once = 3
                self.assertEqual(self.start(["sh", "-ec", "%s --pause 0 --base-url %s" % (
                    lines[1], server.url)]), code, self.text)
        for name in re.findall(r"cachecheck[a-z-]*\.(?:json|md|xml)", text):
            self.assertTrue(os.path.exists(os.path.join(self.work, name)), name)
        self.assertIn("exit_codes: 2", text)

    def test_unittest_example(self):
        self.framework("example_unittest.py", ["-m", "unittest", "-v", "test_cache"], "skipped")

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "pytest is not installed")
    def test_pytest_example(self):
        self.framework("example_pytest.py", ["-m", "pytest", "-rs", "-p", "no:cacheprovider",
                                             "test_cache.py"], "SKIPPED")

    def framework(self, name, argv, skipped):
        shutil.copy(os.path.join(CI, "cachecheck_gate.py"), self.work)
        shutil.copy(os.path.join(CI, name), os.path.join(self.work, "test_cache.py"))
        argv = [sys.executable, "-B"] + argv
        for kind, code, words in (("same", 0, ""), ("differs", 1, "register-1, register-2"),
                                  ("differs-once", 0, skipped)):
            with self.subTest(kind):
                self.saved(kind)
                self.assertEqual(self.start(argv), code, self.text)
                self.assertIn(words, self.text)
                self.assertEqual(skipped in self.text, kind == "differs-once")
                with StandIn("anthropic", kind) as server:
                    server.once = 3
                    self.assertEqual(self.start(argv, CACHECHECK_ARGS="--provider anthropic "
                                                "--model MODEL --n 5 --repeats 3 --max-calls 80 "
                                                "--yes --pause 0 --base-url " + server.url),
                                     code, self.text)
                    self.assertGreaterEqual(len(server.requests), 40)
        shutil.rmtree(os.path.join(self.work, "tests"))
        self.assertEqual(self.start(argv), 0)      # no folder
        self.assertIn(skipped, self.text)
        for option in self.NOTHING:
            with self.subTest(option):
                self.assertEqual(self.start(argv, CACHECHECK_ARGS="--provider anthropic --model m "
                                            + option), 0)
                self.assertIn(skipped, self.text)
                self.assertIn("it wrote no report", self.text)
        hosted.write_text(os.path.join(self.dir, "bin", "llm-cachecheck-hosted"), self.BROKEN)
        self.assertEqual(self.start(argv), 0)
        self.assertIn("it wrote no report", self.text)

    def test_workflow_inputs(self):
        """The with: block of each GitHub example, run by the driver."""
        script, env = load("run_action_locally"), dict(self.env, RUNNER_TEMP=self.dir)
        for name in ("hosted", "offline", "local"):
            text = read(os.path.join(CI, "github-%s.yml" % name))
            start = text.index("        with:\n          mode:")
            given = {}
            for line in text[start:].splitlines()[1:]:
                found = re.fullmatch(r"          ([a-z-]+): (.*)", line)
                if not found:
                    break
                given[found.group(1)] = found.group(2)
            self.assertEqual(given["mode"], name)
            strict = [("misses-vary", 2)] if name == "offline" else []
            self.assertEqual("fail-on" in given, name == "offline")
            for kind, code in [("same", 0), ("differs", 1)] + strict:
                with self.subTest((name, kind)):
                    if name == "local":
                        server = self.ollama("reuses" if kind == "same" else kind)
                        given.update({"base-url": server.url, "model": test_local_runtime.TAG})
                        result = script.run(given, env)
                    elif name == "offline":
                        given["responses"] = os.path.join(self.work, *self.saved(kind).split("/"))
                        result = script.run(given, env)
                    else:
                        with StandIn("anthropic", kind) as server:
                            result = script.run(dict(given, **{"base-url": server.url,
                                                               "args": "--pause 0"}), env)
                            self.assertEqual(len(server.requests), 75 if code else 40)
                    self.assertEqual(result[0], code, result[1])


class FilesTest(unittest.TestCase):
    def files(self):
        names = ["ci_report.py", "test_ci.py", "CI.md", "reference/CI.md", "local_runtime.py", "LOCAL.md",
                 "reference/LOCAL.md", "test_second_test.py", "test_shared_rules.py",
                 "test_local_runtime.py", "local_servers.py", "test_local_servers.py"]
        return ([os.path.join(HERE, n) for n in names] + glob.glob(os.path.join(CI, "*.*"))
                + glob.glob(os.path.join(HERE, "action", "*.*")))

    def test_plain_files(self):
        for path in self.files():
            with self.subTest(os.path.basename(path)), open(path, "rb") as fh:
                text = fh.read().decode("ascii")
                self.assertNotIn("\r", text)
                if path.endswith(".py"):
                    ast.parse(text, feature_version=(3, 8))
                self.assertIsNone(re.search(r"/Use" r"rs/|/home/[a-z]|[\w.]+@[\w-]+\.(?:com|org)", text))

    def test_the_guide_names_every_file_and_option(self):
        guide = read(os.path.join(HERE, "reference", "CI.md"))
        for path in glob.glob(os.path.join(CI, "*.*")):
            self.assertIn(os.path.basename(path), guide)
        for name in re.findall(r"\(\.\./examples/ci/([^)#]+)\)", guide):
            self.assertTrue(os.path.exists(os.path.join(CI, name)), name)
        defaults, _, _, outputs = load("run_action_locally").read_action()
        for name in list(defaults) + outputs:
            self.assertIn("`%s`" % name, guide)
        self.assertIn("`divergence-or-no-verdict`", guide)
        for name in ("--junit", "--markdown", "--no-text"):
            self.assertIn(name, read(os.path.join(HERE, "reference", "LOCAL.md")))

    def test_yaml_blocks_of_the_guide_are_in_the_examples(self):
        guide = read(os.path.join(HERE, "CI.md")) + read(os.path.join(HERE, "reference", "CI.md"))
        examples = [read(p) for p in glob.glob(os.path.join(CI, "*.yml"))]
        for block in re.findall(r"```yaml\n(.*?)```", guide, re.S):
            self.assertTrue(any(block in text for text in examples), block)


if __name__ == "__main__":
    unittest.main()
