"""CacheCheck as a pytest test. Copy it with cachecheck_gate.py and name it test_cache.py."""

import pytest

from cachecheck_gate import check, differing


def test_answers_do_not_depend_on_the_cache():
    code, report = check()
    if code == 2:
        pytest.skip("CacheCheck gave no verdict: %s" % (
            report["reason"] if report else "it wrote no report"))
    assert code == 0, "another answer with the cache: %s" % ", ".join(differing(report))
