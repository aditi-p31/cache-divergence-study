"""CacheCheck as a unittest test. Copy it with cachecheck_gate.py and name it test_cache.py."""

import unittest

from cachecheck_gate import check, differing


class CacheTest(unittest.TestCase):
    def test_answers_do_not_depend_on_the_cache(self):
        code, report = check()
        if code == 2:
            self.skipTest("CacheCheck gave no verdict: %s" % (
                report["reason"] if report else "it wrote no report"))
        self.assertEqual(code, 0, "another answer with the cache: %s" % ", ".join(
            differing(report)))


if __name__ == "__main__":
    unittest.main()
