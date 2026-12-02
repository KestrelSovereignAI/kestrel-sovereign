"""An idle Stop owner whose heartbeat thread is down, and the fences it costs (#4295).

A heartbeat thread that renewed the owner and then exited, while the owner
holds no work, refuses nothing: the next admission restarts it. Before #4295
health read ``healthy`` then. A restart a lease or more after the identity's
last accepted renewal lapses that identity (#4280, M2), so the admission
fences an owner that holds nothing and re-establishes ownership under a new
epoch, and that fence was counted with every fence that cancelled turns.

Per the architect's ruling on #4295:

1. health reports a third owner state, ``idle_heartbeat_down``: a warning,
   not ``self_fenced``, so admission works and readiness passes;
2. the ``FENCED`` line and health count fences that cancelled nothing apart
   from fences that cancelled work;
3. the dead thread is not restarted before the next admission.

Every case runs on SQLite and PostgreSQL.
"""

import asyncio
import logging
import threading
import time
from unittest.mock import AsyncMock

import pytest

# Imported at collection: importing the server configures logging, which
# would drop a test's caplog handler if it happened inside that test.
from kestrel_sovereign.server import (
    _agent_detailed_health,
    _distributed_invocation_owner_fence_reason,
    _distributed_invocation_owner_status,
    _distributed_invocation_owners_healthy,
)
from kestrel_sovereign.stop.invocation import (
    OWNER_HEALTHY,
    OWNER_IDLE_HEARTBEAT_DOWN,
    OWNER_SELF_FENCED,
    OwnerFenceCounts,
)
from kestrel_sovereign.stop.owner_heartbeat import LEASE_LAPSED, LEASE_MISSING
from tests.unit.test_distributed_stop_invocations import (
    _ReplicaAgent,
    _patch_heartbeat_renewal,
    _stop_relay,
    _wait_for,
)
from tests.unit.test_stop_owner_lease import (  # noqa: F401 - the imported fixture
    _LEASE,
    _HeartbeatKilled,
    _admit,
    _suffix,
    stop_database,
)

_SAMPLED_LEASE = 2.0
_DOWN_REASON = (
    "epoch 1: the heartbeat thread has exited (it raised _HeartbeatKilled) "
    "while the owner holds no work; the next admission restarts it"
)


class _HealthReportingAgent(_ReplicaAgent):
    """A replica agent whose own health checks all pass.

    Detailed health then shows only what the Stop owner adds to it.
    """

    def __init__(self, agent_id: str):
        super().__init__(agent_id)
        feature = type("HealthFeature", (), {})()
        feature.get_latest = AsyncMock(
            return_value={"status": "healthy", "overall_healthy": True, "checks": []}
        )
        self.features = {"HealthFeature": feature}


def _killable_renewals(monkeypatch) -> threading.Event:
    """Setting the returned event ends the heartbeat thread at its next renewal."""

    kill = threading.Event()

    async def renewal(original, store, owner_id, **kwargs):
        if kill.is_set():
            kill.clear()
            raise _HeartbeatKilled()
        return await original(store, owner_id, **kwargs)

    _patch_heartbeat_renewal(monkeypatch, renewal)
    return kill


def _fenced_lines(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "kestrel_sovereign.stop.invocation"
        and "Distributed Stop owner FENCED" in record.getMessage()
    ]


def _owner_check(health: dict) -> dict:
    (check,) = (
        check
        for check in health["checks"]
        if check["name"] == "distributed_invocation_owner"
    )
    return check


def _counts(work: int, nothing: int) -> dict:
    return {"fences_cancelled_work": work, "fences_cancelled_nothing": nothing}


async def _delete_lease_row(store, owner_id: str) -> None:
    await store.lease_db.execute(
        "DELETE FROM stop_owner_leases WHERE owner_id = ?", (owner_id,)
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_an_idle_owner_whose_heartbeat_exited_warns_admits_and_is_not_restarted_early(
    stop_database,  # noqa: F811 - the imported fixture
    monkeypatch,
    caplog,
):
    """(1) and (3): the idle owner's thread dies. Health reads
    ``idle_heartbeat_down`` through the server, as a warning that passes
    readiness, and the thread is left down past a lease of relay polls. The
    next admission restarts it, pays for one fence that cancelled nothing,
    and is admitted (2)."""

    caplog.set_level(logging.ERROR, logger="kestrel_sovereign.stop.invocation")
    kill = _killable_renewals(monkeypatch)
    _database, _store, registry = await stop_database.owner()
    agent = _HealthReportingAgent(f"did:test:idle-heartbeat-down-{_suffix()}")
    registry.attach(agent)
    heartbeat = registry._heartbeat
    first_owner_id = registry._owner_id
    assert registry.owner_lifecycle_status == OWNER_HEALTHY

    kill.set()
    await _wait_for(lambda: not heartbeat.alive)

    # (1) The third state, through the registry and the server.
    assert registry.owner_lifecycle_status == OWNER_IDLE_HEARTBEAT_DOWN
    assert registry.owner_fence_reason is None
    assert registry.owner_heartbeat_down_reason == _DOWN_REASON
    assert _distributed_invocation_owner_status(agent) == OWNER_IDLE_HEARTBEAT_DOWN
    assert _distributed_invocation_owner_fence_reason(agent) is None
    assert _distributed_invocation_owners_healthy(agent, None)
    health = await _agent_detailed_health(agent)
    assert health["status"] == "degraded"
    assert health["overall_healthy"] is False
    assert health["checks"] == [
        {
            "name": "distributed_invocation_owner",
            "status": "warn",
            "message": (
                "Invocation owner heartbeat thread is not running while the "
                f"owner is idle; admission restarts it ({_DOWN_REASON})"
            ),
            "duration_ms": 0.0,
            "details": _counts(0, 0),
        }
    ]

    # (3) Past the identity's lease, and then a lease of relay polls more,
    # nothing restarted the thread and nothing fenced.
    last = heartbeat.latest_accepted(first_owner_id)
    await _wait_for(lambda: time.monotonic() - last.started >= _LEASE)
    await asyncio.sleep(_LEASE)
    assert heartbeat.launches == 1
    assert not heartbeat.alive
    assert registry.owner_lifecycle_status == OWNER_IDLE_HEARTBEAT_DOWN
    assert registry.fences == []
    assert registry.owner_fence_counts == OwnerFenceCounts(
        cancelled_work=0, cancelled_nothing=0
    )

    # Admission still works. It restarts the thread a lease after the
    # identity's last accepted renewal, which lapses it (#4280, M2): one
    # fence of the idle owner, then a new identity under epoch 2.
    await _admit(registry, agent)
    assert heartbeat.launches == 2
    assert heartbeat.alive
    assert heartbeat.lease_over(first_owner_id).over.outcome == LEASE_LAPSED
    assert registry.owner_epoch == 2
    assert registry.owner_lifecycle_status == OWNER_HEALTHY
    assert registry.owner_heartbeat_down_reason is None

    # (2) That fence cancelled nothing, and is counted as such.
    assert len(registry.fences) == 1
    assert registry.owner_fence_counts == OwnerFenceCounts(
        cancelled_work=0, cancelled_nothing=1
    )
    (fenced,) = _fenced_lines(caplog)
    assert "0 in-flight generation(s) self-fenced" in fenced, fenced
    assert fenced.endswith(
        "Fences by this registry, this one included: 0 that cancelled work, "
        "1 that cancelled nothing."
    ), fenced
    health = await _agent_detailed_health(agent)
    assert health["status"] == "healthy"
    assert health["overall_healthy"] is True
    assert _owner_check(health) == {
        "name": "distributed_invocation_owner",
        "status": "pass",
        "message": "Invocation owner admits work",
        "duration_ms": 0.0,
        "details": _counts(0, 1),
    }


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_heartbeat_that_exits_while_the_owner_holds_work_is_never_idle_down(
    stop_database,  # noqa: F811 - the imported fixture
    monkeypatch,
):
    """``idle_heartbeat_down`` is for an idle owner only. With a generation in
    flight the thread's death lets the lease lapse and fences, and that fence
    is counted as one that cancelled work."""

    kill = _killable_renewals(monkeypatch)
    # A lease long enough that the window between the thread's death and
    # the lapse is sampled many times, even on a loaded runner.
    _database, _store, registry = await stop_database.owner(lease=_SAMPLED_LEASE)
    agent = _HealthReportingAgent(f"did:test:busy-heartbeat-down-{_suffix()}")
    registry.attach(agent)
    heartbeat = registry._heartbeat
    await _admit(registry, agent)

    # The state as the fence leaves it. The fence runs on the registry's
    # loop, and this wrapper reads the state in the same synchronous call,
    # so the relay cannot re-establish ownership first; ``registry.fences``
    # and ``at_fence`` gain their entries in that one call.
    at_fence = []
    fail_closed = registry._fail_closed_owner

    def fencing(*args, **kwargs):
        was_lost = registry._lease_lost
        fail_closed(*args, **kwargs)
        if registry._lease_lost and not was_lost:
            at_fence.append(registry.owner_lifecycle_status)

    registry._fail_closed_owner = fencing

    kill.set()
    await _wait_for(lambda: not heartbeat.alive)
    samples = []
    deadline = time.monotonic() + 10 * _SAMPLED_LEASE
    while not registry.fences:
        assert time.monotonic() < deadline, "the owner holding work never fenced"
        samples.append(registry.owner_lifecycle_status)
        await asyncio.sleep(0.005)

    assert samples, "the window between the thread's death and the fence was not sampled"
    assert samples[0] == OWNER_HEALTHY
    assert OWNER_IDLE_HEARTBEAT_DOWN not in samples, samples
    # The fence that ended the loop went through the wrapper.
    assert at_fence[0] == OWNER_SELF_FENCED
    assert registry.fences[0][1].startswith("owner lease not renewed for ")
    assert "the heartbeat thread has exited" in registry.fences[0][1]
    assert registry.owner_fence_counts == OwnerFenceCounts(
        cancelled_work=1, cancelled_nothing=0
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_fenced_idle_owner_whose_heartbeat_is_down_reads_self_fenced(
    stop_database,  # noqa: F811 - the imported fixture
    monkeypatch,
):
    """A fence outranks ``idle_heartbeat_down``: a fenced owner refuses
    admission, so health reads ``self_fenced`` and fails readiness, naming the
    fence, even while the idle owner's thread is down."""

    kill = _killable_renewals(monkeypatch)
    _database, _store, registry = await stop_database.owner()
    agent = _HealthReportingAgent(f"did:test:fenced-idle-down-{_suffix()}")
    registry.attach(agent)
    heartbeat = registry._heartbeat
    # Nothing re-establishes ownership while the state is read.
    await _stop_relay(registry)
    kill.set()
    await _wait_for(lambda: not heartbeat.alive)
    assert registry.owner_lifecycle_status == OWNER_IDLE_HEARTBEAT_DOWN

    registry._fail_closed_owner("owner lease lost while its heartbeat was down")

    assert registry.owner_lifecycle_status == OWNER_SELF_FENCED
    assert registry.owner_heartbeat_down_reason is None
    reason = registry.owner_fence_reason
    assert reason.startswith(
        "epoch 1: owner lease lost while its heartbeat was down; "
    ), reason
    assert _distributed_invocation_owner_status(agent) == OWNER_SELF_FENCED
    assert not _distributed_invocation_owners_healthy(agent, None)
    health = await _agent_detailed_health(agent)
    assert health["status"] == "unhealthy"
    assert _owner_check(health) == {
        "name": "distributed_invocation_owner",
        "status": "fail",
        "message": f"Invocation owner lease was lost; replica is fenced ({reason})",
        "duration_ms": 0.0,
        "details": _counts(0, 1),
    }


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_fences_are_counted_apart_by_whether_they_cancelled_work(
    stop_database,  # noqa: F811 - the imported fixture
    caplog,
):
    """(2) A fence with a turn in flight and a fence of the idle owner that
    replaced it: the ``FENCED`` lines and health name each total apart, so
    the idle one does not read as a fence that cancelled turns."""

    caplog.set_level(logging.ERROR, logger="kestrel_sovereign.stop.invocation")
    _database, store, registry = await stop_database.owner()
    agent = _HealthReportingAgent(f"did:test:fence-counts-{_suffix()}")
    registry.attach(agent)
    await _admit(registry, agent)
    first_owner_id = registry._owner_id
    health = await _agent_detailed_health(agent)
    assert _owner_check(health)["details"] == _counts(0, 0)

    # A lost lease row fences the owner that holds the turn.
    await _delete_lease_row(store, first_owner_id)
    await _wait_for(lambda: registry.owner_epoch == 2 and not registry._lease_lost)
    assert registry.owner_fence_counts == OwnerFenceCounts(
        cancelled_work=1, cancelled_nothing=0
    )

    # The owner that replaced it holds nothing: its fence cancels nothing.
    second_owner_id = registry._owner_id
    assert registry._lease_owned_generation_ids() == ()
    await _delete_lease_row(store, second_owner_id)
    await _wait_for(lambda: registry.owner_epoch == 3 and not registry._lease_lost)

    assert registry._heartbeat.lease_over(first_owner_id).over.outcome == LEASE_MISSING
    assert registry._heartbeat.lease_over(second_owner_id).over.outcome == LEASE_MISSING
    assert registry.owner_fence_counts == OwnerFenceCounts(
        cancelled_work=1, cancelled_nothing=1
    )
    first, second = _fenced_lines(caplog)
    assert "1 in-flight generation(s) self-fenced" in first, first
    assert first.endswith(
        "Fences by this registry, this one included: 1 that cancelled work, "
        "0 that cancelled nothing."
    ), first
    assert "0 in-flight generation(s) self-fenced" in second, second
    assert second.endswith(
        "Fences by this registry, this one included: 1 that cancelled work, "
        "1 that cancelled nothing."
    ), second
    health = await _agent_detailed_health(agent)
    assert health["status"] == "healthy"
    assert _owner_check(health) == {
        "name": "distributed_invocation_owner",
        "status": "pass",
        "message": "Invocation owner admits work",
        "duration_ms": 0.0,
        "details": _counts(1, 1),
    }
