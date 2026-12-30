"""The suite removes a passing test's ``tmp_path`` as soon as the test ends.

pytest's default retention keeps every test's temporary directory, for the
last three sessions. The unit tier writes a SQLite file or more per test, and
in a fixed scratch space (a container's 2 GiB tmpfs) that filled it a quarter
of the way through a serial run. ``failed`` keeps the directory of a test
whose call failed, where it is wanted for debugging; one that errors in setup
or teardown loses it.
"""


def test_a_passing_tests_tmp_path_is_removed_when_it_ends(pytestconfig):
    assert pytestconfig.getini("tmp_path_retention_policy") == "failed"
