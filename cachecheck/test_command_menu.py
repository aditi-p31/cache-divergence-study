"""Keep the installed workflow menu and the original entry points interchangeable."""
import contextlib
import io
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import cachecheck as cc
import check
from examples import scored_pairs


class Menu(unittest.TestCase):
    def test_match_distribution(self):
        project = Path(__file__).with_name("pyproject.toml").read_text(encoding="utf-8")
        entries = re.findall(r'^llm-cachecheck-([\w-]+) = "llm_cachecheck\.(\w+):main"$',
                             project, re.M)
        self.assertTrue(entries)
        # check is the only command without a second name.
        self.assertEqual(dict(entries, check="check"), cc._COMMANDS)
        self.assertEqual(len(entries) + 1, sum(len(group) for _, group in cc._COMMAND_GROUPS))

    def test_package_description_links_work_outside_the_repository(self):
        # PyPI renders README.md without a checkout to resolve relative paths.
        root = Path(__file__).parent
        text = (root / "README.md").read_text(encoding="utf-8")
        base = "https://github.com/aditi-p31/cache-divergence-study/blob/main/cachecheck/"
        links = re.findall(r"\]\(([^)]+)\)", text)
        self.assertTrue(links)
        for link in links:
            with self.subTest(url=link):
                self.assertTrue(link.startswith(("https://", "#")))
                if link.startswith(base):
                    self.assertTrue((root / link[len(base):].split("#")[0]).is_file())

    def test_help_offline_and_readable(self):
        with patch.object(cc, "__package__", "llm_cachecheck"), \
             patch.object(cc, "http_json", side_effect=AssertionError), \
             contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cc.main(["help"]), 0)
            for command in cc._COMMANDS:
                self.assertRegex(out.getvalue(), "(?m)^  llm-cachecheck " + re.escape(command) + " +")

    def test_help_for_one_command(self):
        with patch.object(cc, "__package__", "llm_cachecheck"), patch("importlib.import_module") as load:
            load.return_value.main.return_value = 0
            self.assertEqual(cc.main(["help", "replay"]), 0)
            load.return_value.main.assert_called_once_with(["--help"])
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            check.main(["--all-options"])
        self.assertIn("--skip-hit-check", out.getvalue())

    def test_subcommands_forward_arguments_and_status(self):
        with patch.object(cc, "__package__", "llm_cachecheck"):
            for command, module in cc._COMMANDS.items():
                with self.subTest(command=command), patch("importlib.import_module") as load:
                    load.return_value.main.return_value = 2
                    self.assertEqual(cc.main([command, "--help"]), 2)
                    load.assert_called_once_with("." + module, "llm_cachecheck")
                    load.return_value.main.assert_called_once_with(["--help"])

    def test_single_file_stays_standalone(self):
        with patch.object(cc, "__package__", ""), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cc.main(["demo"]), 2)
            self.assertIn("Install llm-cachecheck", err.getvalue())

    def test_pairs_accept_explicit_arguments(self):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as exc:
            scored_pairs.main(["--help"])
        self.assertEqual(exc.exception.code, 0)
