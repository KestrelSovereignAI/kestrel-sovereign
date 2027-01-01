"""A unit test does not inherit the model catalog an earlier test left (#4864, #4750).

``get_catalog_service`` keeps one ``ModelCatalogService`` for the whole
process. What a test loads into it or writes on it stays for every later test
on the same worker. In #4864 that was a route cap a Codex turn reported. In
#4750 it was the static caps of the ``kestrel.toml`` that an integration
test's project carried. For an ``openai:plan/...`` model,
``TokenCounter.get_context_limit`` returns the catalog's route cap before the
per-model limit a test pins. A leftover cap therefore raises the budget that a
later test expects its prompt to overflow, and that test fails with ``DID NOT
RAISE``.

Three tests below make a child pytest run two tests in a fixed order, then
check that both passed, in that order.
"""

from __future__ import annotations

import sys
import textwrap

import pytest

from kestrel_sovereign.llm.model_catalog import get_catalog_service
from tests.shared.child_pytest import PROJECT_ROOT, child_pytest_env, run_in_own_group

#: A liveness bound on the child, not a measurement: it runs two tests.
SUBPROCESS_TIMEOUT_SECONDS = 120

#: Pins a small budget and expects the second turn's prompt to exceed it.
BUDGETED = (
    "tests/unit/test_generation_gate.py"
    "::test_cold_codex_fallback_budgets_the_native_prompt[stream]"
)

#: Sends a real Codex turn whose usage event reports a 100,000-token window,
#: which the adapter records on the catalog as the ``openai:plan`` route cap.
CODEX_TURN = (
    "tests/unit/test_codex_reseed_without_compaction.py"
    "::test_a_reseed_turn_that_lost_rows_compacts_on_the_next_pass_under_the_threshold[plan0]"
)

#: A test outside the unit tier, as the integration test in #4750 was, that
#: leaves the process a catalog with a route cap larger than any budget.
LEAVES_A_CATALOG = textwrap.dedent(
    """
    from kestrel_sovereign.llm.model_catalog import get_catalog_service


    def test_leaves_a_catalog_with_a_route_cap():
        get_catalog_service().set_discovered_route_context_cap("openai:plan", 10_000_000)
    """
)


#: A route that no configuration file or environment variable names, so a cap
#: on it can only have been put there by a test.
PROBE_ROUTE = "catalog-isolation-probe:route"
PROBE_MODEL = f"{PROBE_ROUTE}/model"

#: The unit test below that puts a cap on ``PROBE_ROUTE``.
FILLS_THE_CATALOG = (
    "tests/unit/test_unit_catalog_isolation.py"
    "::test_a_unit_test_may_put_a_cap_on_the_catalog"
)

#: A test outside the unit tier that runs after that unit test, and finds no
#: cap on the probe route.
FINDS_NO_CAP = textwrap.dedent(
    f"""
    from kestrel_sovereign.llm.model_catalog import get_catalog_service


    def test_finds_no_cap_on_the_probe_route():
        assert get_catalog_service().get_route_context_cap({PROBE_MODEL!r}) is None
    """
)


def _run_in_order(tmp_path, *tests: str):
    """Run ``tests`` in the order given, in one child pytest."""
    return run_in_own_group(
        [
            sys.executable, "-m", "pytest",
            "-c", str(PROJECT_ROOT / "pyproject.toml"), "--rootdir", str(PROJECT_ROOT),
            "-p", "no:cacheprovider", "-p", "asyncio", "-o", "addopts=",
            "--basetemp", str(tmp_path / "child-basetemp"), "--color=no", "-v",
            *tests,
        ],
        cwd=tmp_path,
        env=child_pytest_env(),
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )


def _assert_both_passed_in_order(completed, first: str, second: str) -> None:
    output = completed.stdout
    assert completed.returncode == pytest.ExitCode.OK, output
    assert "2 passed" in output, output
    first_at = output.index(f"{first} PASSED")
    second_at = output.index(f"{second} PASSED")
    assert first_at < second_at, output


def test_a_unit_test_may_put_a_cap_on_the_catalog():
    """The first of the last test's pair: a cap set here is one the test sees."""
    catalog = get_catalog_service()
    catalog.set_discovered_route_context_cap(PROBE_ROUTE, 123_456)

    assert catalog.get_route_context_cap(PROBE_MODEL) == 123_456


@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
def test_a_route_cap_a_codex_turn_reported_does_not_budget_the_next_test(tmp_path):
    completed = _run_in_order(
        tmp_path, str(PROJECT_ROOT / CODEX_TURN), str(PROJECT_ROOT / BUDGETED),
    )

    _assert_both_passed_in_order(
        completed, CODEX_TURN.rsplit("::", 1)[1], BUDGETED.rsplit("::", 1)[1],
    )


@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
def test_a_catalog_a_test_outside_the_unit_tier_left_does_not_budget_a_unit_test(tmp_path):
    earlier = tmp_path / "test_leaves_a_catalog.py"
    earlier.write_text(LEAVES_A_CATALOG, encoding="utf-8")

    completed = _run_in_order(tmp_path, str(earlier), str(PROJECT_ROOT / BUDGETED))

    _assert_both_passed_in_order(
        completed, "test_leaves_a_catalog_with_a_route_cap", BUDGETED.rsplit("::", 1)[1],
    )


@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
def test_a_unit_test_leaves_no_catalog_behind_it(tmp_path):
    later = tmp_path / "test_finds_no_cap.py"
    later.write_text(FINDS_NO_CAP, encoding="utf-8")

    completed = _run_in_order(tmp_path, str(PROJECT_ROOT / FILLS_THE_CATALOG), str(later))

    _assert_both_passed_in_order(
        completed, FILLS_THE_CATALOG.rsplit("::", 1)[1], "test_finds_no_cap_on_the_probe_route",
    )
