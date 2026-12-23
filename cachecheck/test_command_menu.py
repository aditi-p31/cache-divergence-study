"""Keep the installed workflow menu and the original entry points interchangeable."""
import contextlib
import io
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import cachecheck as cc
from examples import scored_pairs


class Menu(unittest.TestCase):
    def test_match_distribution(self):
        project = Path(__file__).with_name("pyproject.toml").read_text(encoding="utf-8")
        entries = re.findall(r'^llm-cachecheck-([\w-]+) = "llm_cachecheck\.(\w+):main"$',
                             project, re.M)
        self.assertTrue(entries)
        self.assertEqual(dict(entries), cc._COMMANDS)
        self.assertEqual(len(entries), sum(len(group) for _, group in cc._COMMAND_GROUPS))

    def test_help_offline_and_readable(self):
        with patch.object(cc, "__package__", "llm_cachecheck"), \
             patch.object(cc, "http_json", side_effect=AssertionError), \
             contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cc.main(["help"]), 0)
            menu = out.getvalue()
            for command in cc._COMMANDS:
                self.assertRegex(menu, "(?m)^  " + re.escape(command) + " +")
            out.seek(0)
            out.truncate()
            with self.assertRaises(SystemExit) as exc:
                cc.main(["--help"])
            self.assertEqual(exc.exception.code, 0)
            self.assertIn(menu.strip(), out.getvalue())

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
