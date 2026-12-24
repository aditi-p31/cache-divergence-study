"""The agent skill names only commands and options that exist, and keeps to the limits of the skill format."""

import json
import os
import re
import shlex
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NAME = "check-prompt-cache-answers"
SKILL = os.path.join(ROOT, "skills", NAME, "SKILL.md")


def read(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return f.read()


def commands(text):
    """Every CacheCheck command line in the code blocks and between single backticks."""
    blocks = "".join(re.findall(r"^```sh\n(.*?)^```", text, re.M | re.S))
    lines = blocks.splitlines() + re.findall(r"`([^`\n]+)`", re.sub(r"^```.*?^```", "", text, flags=re.M | re.S))
    return [shlex.split(line) for line in lines if line.startswith("llm-cachecheck")]


@unittest.skipUnless(os.path.exists(SKILL), "the skill is only in the repository")
class AgentSkill(unittest.TestCase):
    def setUp(self):
        self.text = read(SKILL)
        project = read(HERE, "pyproject.toml")
        files = {module: name for name, module in re.findall(r'^"([^"]+)" = "llm_cachecheck/(\w+)\.py"$', project, re.M)}
        self.scripts = {command: files[module or "__init__"] for command, module in
                        re.findall(r'^(llm-cachecheck[\w-]*) = "llm_cachecheck\.?(\w*):main"$', project, re.M)}
        self.scripts["llm-cachecheck-check"] = "check.py"
        self.help = {}

    def help_of(self, command):
        if command not in self.help:
            self.assertIn(command, self.scripts)
            # Some commands show steps first. Their options stand in the help of each step.
            step = {"llm-cachecheck-replay": ["run-all"], "llm-cachecheck-compare": ["a.eval"]}.get(command, [])
            done = subprocess.run([sys.executable, "-B", os.path.join(HERE, self.scripts[command])] + step + ["--help"],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.help[command] = done.stdout + " --help"
        return self.help[command]

    def test_every_command_and_option_exists(self):
        found = commands(self.text)
        self.assertGreater(len(found), 8)
        for words in found:
            command = words[0]
            if command == "llm-cachecheck" and len(words) > 1 and not words[1].startswith("--"):
                command += "-" + words[1]       # llm-cachecheck NAME is the same as llm-cachecheck-NAME
                self.assertIn(command, self.scripts)
            for word in words[1:]:
                if word.startswith("--") and word not in ("--help", "--version"):
                    self.assertRegex(self.help_of(command), re.escape(word) + r"(?![\w-])", " ".join(words))

    def test_options_named_alone_exist(self):
        """The start options of the servers are not options of CacheCheck. They stand in the guides."""
        known = "".join(self.help_of(c) for c in ("llm-cachecheck", "llm-cachecheck-local", "llm-cachecheck-hosted"))
        known += read(HERE, "README.md") + read(HERE, "VLLM.md") + read(HERE, "reference", "README.md")
        for option in re.findall(r"`[^`\n]*?(--[a-z-]+)[^`\n]*`", self.text):
            self.assertRegex(known, re.escape(option) + r"(?![\w-])")

    def test_the_format(self):
        """https://agentskills.io/specification, and names that no agent refuses"""
        head = re.match(r"---\n(.*?)\n---\n", self.text, re.S).group(1)
        body = self.text[len(head) + 9:]
        fields = dict(re.findall(r"^([a-z-]+): *(.*)$", head, re.M))
        self.assertLessEqual(set(fields), {"name", "description", "license", "compatibility", "metadata"})
        self.assertEqual(fields["name"], NAME)
        self.assertRegex(NAME, r"^[a-z0-9]+(-[a-z0-9]+)*$")
        description = json.loads(fields["description"])
        self.assertLessEqual(len(description), 1024)
        self.assertNotRegex(description, "[<>]")
        self.assertLess(len(body.splitlines()), 500)
        self.assertLess(len(body.split()), 1500)
        self.assertNotRegex(body, r"\$\d|curl|wget|\| *(ba|z)?sh\b")

    def test_the_marketplace_file_and_the_guide_name_the_skill(self):
        market = json.loads(read(ROOT, ".claude-plugin", "marketplace.json"))
        plugin = market["plugins"][0]
        self.assertEqual(os.path.normpath(os.path.join(ROOT, plugin["source"], plugin["skills"][0], NAME, "SKILL.md")), SKILL)
        guide = read(HERE, "AGENT_SKILL.md")
        self.assertIn("claude plugin install {}@{}".format(plugin["name"], market["name"]), guide)
        self.assertIn("--skill " + NAME, guide)


if __name__ == "__main__":
    unittest.main()
