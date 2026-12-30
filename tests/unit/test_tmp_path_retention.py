"""The suite uses pytest's ``failed`` retention for ``tmp_path``.

pytest then removes a passing test's temporary directory when the test ends
and keeps a failing test's for debugging. Its default keeps them all, and the
unit tier writes a SQLite file or more per test: in a fixed scratch space (a
container's 2 GiB tmpfs) a serial run filled it a quarter of the way through.
"""


def test_the_suite_uses_failed_retention_for_tmp_path(pytestconfig):
    assert pytestconfig.getini("tmp_path_retention_policy") == "failed"
