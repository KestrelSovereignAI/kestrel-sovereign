"""One health pass is bounded and isolated per check (#4515, #4516).

``run_standard_checks`` used to await its checks one after another, so a
wedged database cost one database deadline per database-bound check (#4516),
and one check that raised failed the whole pass, which left HealthFeature
serving its last good result (#4515).
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.features.health import checks as health_checks
from kestrel_sovereign.features.health.checks import run_standard_checks

DATABASE_BOUND = (
    "database",
    "database_size",
    "ownership_repair",
    "scheduler_liveness",
    "scheduled_task_failures",
    "bootstrap_state",
)

CHECK_FUNCTIONS = {
    "resource_locks": "check_resource_locks",
    "database": "check_database",
    "llm_service": "check_llm_service",
    "memory_system": "check_memory_system",
    "disk_space": "check_disk_space",
    "database_size": "check_database_size",
    "ownership_repair": "check_ownership_repair",
    "context_budget": "check_context_budget",
    "scheduler_liveness": "check_scheduler_liveness",
    "scheduled_task_failures": "check_scheduled_task_failures",
    "backup_quota": "check_backup_quota",
    "bootstrap_state": "check_bootstrap_state",
    "signal_audit_log": "check_signal_audit_log",
    "tool_dispatch_audit": "check_tool_dispatch_audit",
    "llm_call_record": "check_llm_call_record",
    "conversation_embeddings": "check_conversation_embeddings",
    "birth_record": "check_birth_record",
    "model_discovery": "check_model_discovery",
}

# Comfortably above one database deadline, well below one per check.
# Large enough that a CI worker stalled for a second or two (#4355) still
# finishes the concurrent run under the bound below, and small enough that
# running the six checks one after another (3 s) still fails it.
DATABASE_TIMEOUT_S = 0.5
BACKSTOP_MARGIN_S = 0.1


def _passing(name):
    async def check(*_args, **_kwargs):
        return {"name": name, "status": "pass", "message": "ok"}

    return check


def _hanging(release: asyncio.Event):
    async def check(*_args, **_kwargs):
        await release.wait()

    return check


def _patched_checks(overrides):
    """Patch every check, passing unless *overrides* names it."""
    patches = []
    for name, function in CHECK_FUNCTIONS.items():
        replacement = overrides.get(name, _passing(name))
        patches.append(patch.object(health_checks, function, replacement))
    return patches


async def _run(overrides, *, guard_s=5.0):
    agent = SimpleNamespace()
    patches = _patched_checks(overrides)
    for active in patches:
        active.start()
    try:
        with patch.object(
            health_checks, "DATABASE_HEALTH_CHECK_TIMEOUT_S", DATABASE_TIMEOUT_S
        ):
            started = time.monotonic()
            # The guard turns a pass that never returns into a failure rather
            # than a hung test run.
            checks = await asyncio.wait_for(
                run_standard_checks(agent, db=object()), timeout=guard_s
            )
            return checks, time.monotonic() - started
    finally:
        for active in reversed(patches):
            active.stop()


@pytest.mark.asyncio
async def test_wedged_database_costs_one_deadline_not_one_per_check():
    release = asyncio.Event()
    try:
        checks, elapsed = await _run(
            {name: _hanging(release) for name in DATABASE_BOUND}
        )
    finally:
        release.set()

    by_name = {check["name"]: check for check in checks}
    for name in DATABASE_BOUND:
        assert by_name[name]["status"] == "fail"
        assert "timed out" in by_name[name]["message"]
    # Serially the six database-bound checks took six deadlines (3 s here,
    # 30 s with the real 5 s deadline). Concurrently they take one.
    assert elapsed < 3 * DATABASE_TIMEOUT_S


@pytest.mark.asyncio
async def test_results_keep_the_standard_order():
    checks, _elapsed = await _run({})

    assert [check["name"] for check in checks] == list(CHECK_FUNCTIONS)


@pytest.mark.asyncio
async def test_a_check_that_raises_fails_alone():
    async def broken(*_args, **_kwargs):
        raise RuntimeError("driver said: password=hunter2")

    checks, _elapsed = await _run({"memory_system": broken})

    assert [check["name"] for check in checks] == list(CHECK_FUNCTIONS)
    by_name = {check["name"]: check for check in checks}
    memory = by_name["memory_system"]
    assert memory["status"] == "fail"
    assert memory["message"] == "Memory system health check raised RuntimeError"
    # Exception text can carry driver detail and is persisted to health_log.
    assert "hunter2" not in memory["message"]
    assert all(
        check["status"] == "pass"
        for name, check in by_name.items()
        if name != "memory_system"
    )
    assert health_checks.derive_overall_status(checks) == "degraded"


@pytest.mark.asyncio
async def test_a_critical_check_that_raises_makes_the_pass_unhealthy():
    async def broken(*_args, **_kwargs):
        raise ValueError("unexpected provider shape")

    checks, _elapsed = await _run({"llm_service": broken})

    llm = next(check for check in checks if check["name"] == "llm_service")
    assert llm["status"] == "fail"
    assert health_checks.derive_overall_status(checks) == "unhealthy"


@pytest.mark.asyncio
async def test_a_check_with_no_deadline_of_its_own_is_cut_off_by_the_backstop():
    release = asyncio.Event()
    try:
        with patch.object(health_checks, "HEALTH_CHECK_BACKSTOP_MARGIN_S", BACKSTOP_MARGIN_S):
            checks, elapsed = await _run({"memory_system": _hanging(release)})
    finally:
        release.set()

    memory = next(check for check in checks if check["name"] == "memory_system")
    assert memory["status"] == "fail"
    assert memory["message"] == (
        "Memory system health check did not finish within "
        f"{DATABASE_TIMEOUT_S + BACKSTOP_MARGIN_S:g} seconds"
    )
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_execution_control_still_propagates():
    async def denied(*_args, **_kwargs):
        raise ExecutionAuthorityError("original authority denied")

    with pytest.raises(ExecutionAuthorityError):
        await _run({"context_budget": denied})
