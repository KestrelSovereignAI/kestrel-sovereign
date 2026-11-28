"""Cross-replica live-work authority for cooperative Stop (#3152)."""

import asyncio
import logging
import re
import threading
import time
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from kestrel_sovereign._async_ownership import await_owned_task
from kestrel_sovereign.execution_custody import (
    execution_cleanup_debts,
    is_execution_control_error,
)

from kestrel_sovereign.agent.invocation import (
    InvocationCancelledError,
    InvocationSelfFencedError,
    bind_async_invocation,
    invocation_scope,
    register_request_delivery,
)
from kestrel_sovereign.agent.request_lifecycle import (
    RequestCompletionDisposition,
    RequestLifecycleMixin,
)
from kestrel_sovereign.agent.turn_lifecycle import TurnLifecycleMixin
from kestrel_sovereign.signals import OrderedLockManager
from kestrel_sovereign.stop import (
    DistributedInvocationRegistry,
    DistributedInvocationStore,
    StopDisposition,
    StopDoor,
    StopOutcome,
    StopReceiptStore,
    StopRequest,
    StopScope,
)


# Short real leases for tests that deliberately exercise expiry (#3330).
# Non-expiry scenarios use the production lease default rather than racing
# ordinary SQLite admission against this test-only accelerated expiry window.
#
# Several tests below need a real SQLite round trip to finish inside the owner
# lease before they reach the expiry they actually assert. At 30-40 ms that
# was a bet on runner speed: with 45 ms of latency injected before each store
# call, five of them failed and one hung for the full per-test timeout, and
# the slower CI event path failed two of them on a tree whose other run
# passed. Tests that need expiry now produce it deterministically -- by
# sleeping past this lease or by gating a reply -- rather than by hoping the
# healthy path is faster than the one they are trying to outlast.
_HEALTHY_LEASE_SECONDS = 0.5
_PAST_HEALTHY_LEASE_SECONDS = _HEALTHY_LEASE_SECONDS + 0.1


def _patch_heartbeat_renewal(monkeypatch, replacement):
    """Route every owner heartbeat's renewal through ``replacement``.

    Only the owner heartbeat renews, on its own thread and event loop
    (#3889), so ``replacement(original, store, owner_id, **kwargs)`` runs
    there. Coordinate with it through ``threading.Event``: an
    ``asyncio.Event`` belongs to the test's loop, not the heartbeat's.
    """

    original = DistributedInvocationStore.poll_owner

    async def renewal(store, owner_id, **kwargs):
        return await replacement(original, store, owner_id, **kwargs)

    monkeypatch.setattr(DistributedInvocationStore, "poll_owner", renewal)


class _ReplicaAgent(RequestLifecycleMixin):
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self._current_request_id = None


class _PublicTurnReplicaAgent(_ReplicaAgent, TurnLifecycleMixin):
    def __init__(self, agent_id: str):
        super().__init__(agent_id)
        self._lock_manager = OrderedLockManager()


class _SelfFencingReplicaAgent(_ReplicaAgent):
    def __init__(self, agent_id: str):
        super().__init__(agent_id)
        self.operation_started = asyncio.Event()
        self.release_operation = asyncio.Event()

    @bind_async_invocation("request_id", track_request_lifecycle=True)
    async def run_turn(self, request_id: str) -> str:
        self.operation_started.set()
        await self.release_operation.wait()
        return request_id


def test_owner_lease_self_fence_is_not_operator_stop():
    """Infrastructure lease loss must never match acknowledged Stop catches."""

    assert not issubclass(InvocationSelfFencedError, InvocationCancelledError)


@pytest.mark.asyncio
async def test_owner_lease_self_fence_has_distinct_cancellation_provenance(
    tmp_path,
):
    """A lease failure cancels work without forging acknowledged Stop."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "self-fence-provenance.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(store)
    agent = _SelfFencingReplicaAgent("did:test:self-fence-provenance")
    registry.attach(agent)
    turn = asyncio.create_task(agent.run_turn("lease-owned-turn"))
    try:
        await agent.operation_started.wait()
        registry._fail_closed_owner()

        with pytest.raises(InvocationSelfFencedError):
            await turn
        assert (
            await agent.wait_for_request_completion("lease-owned-turn")
            is RequestCompletionDisposition.COMPLETED
        )
        assert getattr(agent, "_abandoned_request_generations", {}) == {}
        assert agent.cancel_current_request("lease-owned-turn") is False
    finally:
        agent.release_operation.set()
        await registry.close()
        await db.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_distributed_protocol_has_sqlite_postgres_parity(db_backend):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    store = DistributedInvocationStore(AsyncDatabase(db_backend))
    await store.ensure_schema()
    suffix = uuid4().hex
    generation_id = f"generation-{suffix}"
    agent_id = f"did:test:agent-{suffix}"
    turn_id = f"turn-{suffix}"
    owner_id = f"owner-{suffix}"

    assert await store.register(
        generation_id=generation_id,
        agent_id=agent_id,
        turn_id=turn_id,
        owner_id=owner_id,
        request_generation=1,
    )
    assert await store.agent_has_unsettled_work(agent_id) is True
    ticket = await store.mark_turn(agent_id, turn_id)
    assert ticket.generation_ids == (generation_id,)
    assert len(await store.remaining(ticket.generation_ids)) == 1
    await store.complete(generation_id, owner_id)
    assert await store.remaining(ticket.generation_ids) == ()
    assert await store.agent_has_unsettled_work(agent_id) is False
    assert (
        await store.register(
            generation_id=f"retry-{generation_id}",
            agent_id=agent_id,
            turn_id=turn_id,
            owner_id=owner_id,
            request_generation=2,
        )
        is False
    )


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_public_turn_uuid_binding_has_sqlite_postgres_parity(db_backend):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    store = DistributedInvocationStore(AsyncDatabase(db_backend))
    await store.ensure_schema()
    suffix = uuid4().hex
    generation_id = f"public-generation-{suffix}"
    owner_id = f"public-owner-{suffix}"
    agent_id = f"did:test:public-agent-{suffix}"
    public_turn_id = f"public-turn-{suffix}"

    assert await store.register(
        generation_id=generation_id,
        agent_id=agent_id,
        turn_id=f"private-request-{suffix}",
        owner_id=owner_id,
        request_generation=1,
    )
    assert await store.bind_public_turn(
        generation_id=generation_id,
        owner_id=owner_id,
        agent_id=agent_id,
        turn_id=public_turn_id,
    )
    ticket = await store.mark_public_turn(agent_id, public_turn_id)

    assert ticket.generation_ids == (generation_id,)
    await store.complete(generation_id, owner_id)
    assert await store.remaining(ticket.generation_ids) == ()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_owner_lease_expiry_has_sqlite_postgres_parity(db_backend):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    store = DistributedInvocationStore(AsyncDatabase(db_backend))
    await store.ensure_schema()
    suffix = uuid4().hex
    generation_id = f"expired-{suffix}"
    owner_id = f"owner-{suffix}"
    assert await store.register(
        generation_id=generation_id,
        agent_id=f"did:test:agent-{suffix}",
        turn_id=f"turn-{suffix}",
        owner_id=owner_id,
        request_generation=1,
    )
    stale = "2000-01-01T00:00:00.000+00:00"
    await store._db.execute(
        "UPDATE stop_active_invocations SET heartbeat_at = ? "
        "WHERE generation_id = ?",
        (stale, generation_id),
    )

    poll = await store.poll_owner(owner_id, lease_seconds=0.03)
    reaped = await store.reap_expired(
        (generation_id,), lease_seconds=0.03
    )

    assert poll.live_generation_ids == ()
    assert reaped == (generation_id,)
    assert len(await store.remaining((generation_id,))) == 1
    await store.complete(generation_id, owner_id)
    assert await store.remaining((generation_id,)) == ()


async def _shared_registries(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    path = tmp_path / "distributed-stop.db"
    first_db = await AsyncDatabase.sqlite(str(path))
    second_db = await AsyncDatabase.sqlite(str(path))
    first_store = DistributedInvocationStore(first_db)
    second_store = DistributedInvocationStore(second_db)
    await first_store.ensure_schema()
    first = DistributedInvocationRegistry(first_store, poll_seconds=0.01)
    second = DistributedInvocationRegistry(second_store, poll_seconds=0.01)
    first.start()
    second.start()
    return first_db, second_db, first_store, first, second


async def _wait_until_registered(store, expected: int = 1) -> None:
    for _ in range(100):
        rows = await store._db.fetchall(
            "SELECT generation_id FROM stop_active_invocations"
        )
        if len(rows) == expected:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("distributed invocation registration did not appear")


@pytest.mark.asyncio
async def test_stop_on_replica_b_cancels_invocation_owned_by_replica_a(tmp_path):
    first_db, second_db, store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _ReplicaAgent("did:test:shared-agent")
    replica_a.attach(agent)
    entered = asyncio.Event()

    async def cognition():
        agent.register_active_request("turn-across-replicas")
        assert await agent.await_durable_request_admission("turn-across-replicas")
        agent.bind_request_operation("turn-across-replicas", asyncio.current_task())
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            agent._cleanup_cancelled_request("turn-across-replicas")

    operation = asyncio.create_task(cognition())
    try:
        await entered.wait()
        await _wait_until_registered(store)

        ticket = await replica_b.request_turn(
            "did:test:shared-agent", "turn-across-replicas"
        )
        disposition = await replica_b.wait_for_stop(ticket, timeout_seconds=1.0)

        assert disposition is StopDisposition.STOPPED
        with pytest.raises(asyncio.CancelledError):
            await operation
        assert await store.remaining(ticket.generation_ids) == ()
        durable = await first_db.fetchone(
            "SELECT turn_digest FROM stop_invocation_fences"
        )
        assert durable is not None
        assert durable[0] != "turn-across-replicas"
    finally:
        if not operation.done():
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_public_turn_on_replica_b_cancels_uuid_bound_on_replica_a(tmp_path):
    first_db, second_db, _store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _ReplicaAgent("did:test:shared-public-agent")
    agent.cancel_current_request = MagicMock(return_value=True)
    replica_a.attach(agent)
    try:
        assert await replica_a.register(agent, "private-request", 1)
        assert await replica_a.bind_public_turn(
            agent,
            "public-turn",
            "private-request",
            1,
        )

        ticket = await replica_b.request_public_turn(
            agent.agent_id,
            "public-turn",
        )
        for _ in range(100):
            if agent.cancel_current_request.called:
                break
            await asyncio.sleep(0.01)

        assert len(ticket.generation_ids) == 1
        agent.cancel_current_request.assert_called_once_with(
            request_id="private-request",
            generation=1,
        )
    finally:
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_overlapping_same_id_deliveries_own_distinct_durable_generations(
    tmp_path,
):
    """A transport retry is a new delivery; only its nested calls are idempotent."""

    first_db, second_db, store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _PublicTurnReplicaAgent("did:test:overlapping-retries")
    replica_a.attach(agent)
    both_registered = asyncio.Event()
    release = asyncio.Event()
    registrations: list[tuple[int, int, str]] = []
    request_id = "shared-transport-retry"
    # Model an orchestrator that spawns independent delivery tasks while its
    # own wrapper is active. Context inheritance alone is not nesting proof;
    # the explicit top-level boundary must override this inherited generation.
    inherited_generation = register_request_delivery(
        agent, request_id, nested=False
    )

    async def delivery(index: int) -> None:
        generation = register_request_delivery(agent, request_id, nested=False)
        try:
            assert await agent.await_durable_request_admission(request_id)
            # The decorated cognition registration for this same delivery joins
            # its task-local generation rather than allocating another row.
            nested_generation = register_request_delivery(
                agent, request_id, nested=True
            )
            assert await agent.await_durable_request_admission(request_id)
            registrations.append((generation, nested_generation, request_id))
            if len(registrations) == 2:
                both_registered.set()
            await both_registered.wait()
            async with agent._turn_lifecycle() as turn_id:
                assert await agent.await_durable_turn_admission(
                    turn_id,
                    request_id,
                    generation,
                )
                await release.wait()
        finally:
            agent._cleanup_cancelled_request(request_id)
            agent._cleanup_cancelled_request(request_id)

    first = asyncio.create_task(delivery(1))
    second = asyncio.create_task(delivery(2))
    try:
        await asyncio.wait_for(both_registered.wait(), timeout=1)
        top_level_generations = [registration[0] for registration in registrations]
        assert len(set(top_level_generations)) == 2
        assert inherited_generation not in top_level_generations
        assert all(
            generation == nested_generation
            for generation, nested_generation, _ in registrations
        )
        await _wait_until_registered(store, expected=2)
        rows = await first_db.fetchall(
            "SELECT generation_id, request_generation "
            "FROM stop_active_invocations ORDER BY request_generation"
        )
        assert len({row[0] for row in rows}) == 2
        assert {row[1] for row in rows} == set(top_level_generations)
        release.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=1)
    finally:
        release.set()
        for operation in (first, second):
            if not operation.done():
                operation.cancel()
        await asyncio.gather(first, second, return_exceptions=True)
        agent._cleanup_cancelled_request(
            request_id,
            generation=inherited_generation,
        )
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_public_turn_fence_wins_before_durable_binding(tmp_path):
    first_db, second_db, _store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _ReplicaAgent("did:test:public-bind-race")
    replica_a.attach(agent)
    try:
        assert await replica_a.register(agent, "private-request", 1)
        ticket = await replica_b.request_public_turn(
            agent.agent_id,
            "public-turn-not-bound-yet",
        )

        assert ticket.generation_ids == ()
        assert not await replica_a.bind_public_turn(
            agent,
            "public-turn-not-bound-yet",
            "private-request",
            1,
        )
    finally:
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_request_stop_mark_wins_before_public_turn_binding(tmp_path):
    """Binding cannot admit cognition after an exact request Stop commits."""

    first_db, second_db, _store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _ReplicaAgent("did:test:request-stop-bind-race")
    replica_a.attach(agent)
    try:
        assert await replica_a.register(agent, "private-request", 1)
        ticket = await replica_b.request_turn(agent.agent_id, "private-request")

        assert ticket.generation_ids
        assert not await replica_a.bind_public_turn(
            agent,
            "public-turn",
            "private-request",
            1,
        )
    finally:
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_exact_stop_fence_wins_before_remote_registration(tmp_path):
    first_db, second_db, store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _ReplicaAgent("did:test:shared-agent")
    replica_a.attach(agent)
    try:
        ticket = await replica_b.request_turn(
            "did:test:shared-agent", "turn-not-registered-yet"
        )
        assert await replica_b.wait_for_stop(ticket) is (
            StopDisposition.ALREADY_COMPLETE
        )

        agent.register_active_request("turn-not-registered-yet")
        admitted = await agent.await_durable_request_admission(
            "turn-not-registered-yet"
        )

        assert admitted is False
        assert agent.is_request_cancelled("turn-not-registered-yet") is True
        agent._cleanup_cancelled_request("turn-not-registered-yet")
        assert await store._db.fetchone("SELECT 1 FROM stop_active_invocations") is None
    finally:
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_unjoined_remote_owner_is_unreachable_not_already_complete(tmp_path):
    first_db, second_db, store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    # Stop the relay while preserving its durable owner row, modeling an
    # unresponsive process whose database connection and lease have not yet
    # been retired.
    agent = _ReplicaAgent("did:test:shared-agent")
    replica_a.attach(agent)
    agent.register_active_request("wedged-turn")
    assert await agent.await_durable_request_admission("wedged-turn")
    await _wait_until_registered(store)
    replica_a._relay_task.cancel()
    await asyncio.gather(replica_a._relay_task, return_exceptions=True)
    replica_a._relay_task = None
    try:
        ticket = await replica_b.request_turn("did:test:shared-agent", "wedged-turn")
        assert (
            await replica_b.wait_for_stop(ticket, timeout_seconds=0.05)
            is StopDisposition.UNREACHABLE
        )
    finally:
        agent._cleanup_cancelled_request("wedged-turn")
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_expired_crashed_owner_stays_unreachable_until_owner_cleanup(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    path = tmp_path / "expired-owner.db"
    first_db = await AsyncDatabase.sqlite(str(path))
    second_db = await AsyncDatabase.sqlite(str(path))
    store = DistributedInvocationStore(first_db)
    waiter_store = DistributedInvocationStore(second_db)
    await store.ensure_schema()
    generation_id = "crashed-generation"
    try:
        assert await store.register(
            generation_id=generation_id,
            agent_id="did:test:crashed-agent",
            turn_id="crashed-turn",
            owner_id="crashed-owner",
            request_generation=1,
        )
        await first_db.execute(
            "UPDATE stop_active_invocations SET heartbeat_at = ? "
            "WHERE generation_id = ?",
            ("2000-01-01T00:00:00.000+00:00", generation_id),
        )
        waiter = DistributedInvocationRegistry(
            waiter_store,
            poll_seconds=0.01,
            owner_lease_seconds=0.03,
        )
        ticket = await waiter.request_turn(
            "did:test:crashed-agent", "crashed-turn"
        )

        assert (
            await waiter.wait_for_stop(ticket, timeout_seconds=0.2)
            is StopDisposition.UNREACHABLE
        )
        assert len(await store.remaining((generation_id,))) == 1

        repeated = await waiter.request_turn(
            "did:test:crashed-agent", "crashed-turn"
        )
        assert repeated.generation_ids == (generation_id,)
        repeated_agent = await waiter.request_agent("did:test:crashed-agent")
        assert repeated_agent.generation_ids == (generation_id,)

        await store.complete(generation_id, "wrong-owner")
        assert len(await store.remaining((generation_id,))) == 1
        await store.complete(generation_id, "crashed-owner")
        assert await store.remaining((generation_id,)) == ()
        assert (
            await waiter.wait_for_stop(ticket, timeout_seconds=0.2)
            is StopDisposition.STOPPED
        )
    finally:
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_expired_owner_cannot_revive_its_heartbeat(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "non-revivable-owner.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    try:
        assert await store.register(
            generation_id="expired-generation",
            agent_id="did:test:expired-agent",
            turn_id="expired-turn",
            owner_id="expired-owner",
            request_generation=1,
        )
        stale = "2000-01-01T00:00:00.000+00:00"
        await db.execute(
            "UPDATE stop_active_invocations SET heartbeat_at = ?",
            (stale,),
        )

        poll = await store.poll_owner(
            "expired-owner", lease_seconds=0.03
        )
        row = await db.fetchone(
            "SELECT heartbeat_at FROM stop_active_invocations "
            "WHERE generation_id = ?",
            ("expired-generation",),
        )

        assert poll.live_generation_ids == ()
        assert poll.stop_generation_ids == ()
        assert row == (stale,)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_owner_that_cannot_renew_self_fences_and_refuses_new_work(
    tmp_path, monkeypatch
):
    first_db, second_db, store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _ReplicaAgent("did:test:self-fenced-agent")
    replica_a.attach(agent)
    entered = asyncio.Event()

    async def cognition():
        agent.register_active_request("partitioned-turn")
        assert await agent.await_durable_request_admission("partitioned-turn")
        agent.bind_request_operation("partitioned-turn", asyncio.current_task())
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            agent._cleanup_cancelled_request("partitioned-turn")

    operation = asyncio.create_task(cognition())
    healthy_owner_id = replica_b._owner_id

    async def partition_replica_a(original, store, owner_id, **kwargs):
        if owner_id == healthy_owner_id:
            return await original(store, owner_id, **kwargs)
        raise RuntimeError("database partition")

    try:
        # Race admission against the operation: an admission that self-fences
        # never sets `entered`, and waiting on the event alone would hang until
        # the per-test timeout instead of surfacing that error.
        entering = asyncio.ensure_future(entered.wait())
        await asyncio.wait(
            {entering, operation}, return_when=asyncio.FIRST_COMPLETED
        )
        entering.cancel()
        if operation.done():
            operation.result()
        _patch_heartbeat_renewal(monkeypatch, partition_replica_a)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(operation, timeout=10)
        assert replica_a._lease_lost is True
        assert replica_a.owner_lifecycle_status == "self_fenced"
        with pytest.raises(InvocationSelfFencedError):
            await replica_a.register(agent, "later-turn", 2)
        assert "owner lease store unavailable (RuntimeError)" in (
            replica_a.owner_fence_reason
        )
        assert replica_b.owner_lifecycle_status == "healthy"
    finally:
        monkeypatch.undo()
        if not operation.done():
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


async def _wait_for(predicate, *, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("condition was not reached")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_missed_renewal_fences_in_flight_then_admits_under_new_epoch(
    tmp_path, monkeypatch
):
    """One missed renewal must not fence every later turn (#3337)."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "owner-reacquisition.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    agent = _SelfFencingReplicaAgent("did:test:owner-reacquisition")
    registry.attach(agent)
    original_settle = store.settle
    faulted = threading.Event()
    settle_entered = asyncio.Event()
    release_settle = asyncio.Event()

    async def settle_after_successor(generation_id, owner_id, disposition, **kwargs):
        # Keep the fenced generation locally owned until a successor owner
        # exists, then fail that attempt, so the settlement that finally
        # lands is a retry issued under the successor's epoch.
        if not settle_entered.is_set():
            settle_entered.set()
            await release_settle.wait()
            raise RuntimeError("transient settlement failure")
        await original_settle(generation_id, owner_id, disposition, **kwargs)

    async def one_missed_renewal(original, store, owner_id, **kwargs):
        if not faulted.is_set():
            # One renewal answers after the lease it was renewing expired.
            faulted.set()
            await asyncio.sleep(_PAST_HEALTHY_LEASE_SECONDS)
        return await original(store, owner_id, **kwargs)

    in_flight = asyncio.create_task(agent.run_turn("in-flight-turn"))
    try:
        await asyncio.wait_for(agent.operation_started.wait(), timeout=10)
        fenced_owner_id = registry._owner_id
        fenced_generation_id = next(iter(registry._active))
        assert registry.owner_epoch == 1

        _patch_heartbeat_renewal(monkeypatch, one_missed_renewal)
        store.settle = settle_after_successor
        registry.start()

        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(in_flight, timeout=10)
        assert faulted.is_set()
        await asyncio.wait_for(settle_entered.wait(), timeout=10)

        later = _ReplicaAgent("did:test:owner-reacquisition")
        assert await registry.register(later, "later-turn", 1)

        assert registry.owner_lifecycle_status == "healthy"
        assert registry.owner_fence_reason is None
        assert registry.owner_epoch == 2
        assert registry._owner_id != fenced_owner_id
        later_generation_id = registry._by_local_generation[
            (id(later), "later-turn", 1)
        ]
        row = await db.fetchone(
            "SELECT owner_id FROM stop_active_invocations "
            "WHERE generation_id = ?",
            (later_generation_id,),
        )
        assert row == (registry._owner_id,)

        # The successor's heartbeat renews only its own rows: the fenced
        # generation, still awaiting settlement, cannot read as its loss.
        await asyncio.sleep(0.1)
        assert registry.owner_lifecycle_status == "healthy"
        assert fenced_generation_id in registry._active

        # The fenced generation settles under the identity that wrote it,
        # not under its successor, and the new owner never renews it.
        release_settle.set()
        await _wait_for(lambda: fenced_generation_id not in registry._active)
        assert await store.remaining((fenced_generation_id,)) == ()
        assert (
            await store.read_owner(
                fenced_owner_id, lease_seconds=_HEALTHY_LEASE_SECONDS
            )
        ).live_generation_ids == ()
    finally:
        agent.release_operation.set()
        release_settle.set()
        monkeypatch.undo()
        store.settle = original_settle
        await asyncio.gather(in_flight, return_exceptions=True)
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_failed_reacquisition_stays_fenced_and_names_its_reason(
    tmp_path, monkeypatch
):
    """No new owner without a proven lease clock; the relay heals later."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "failed-reacquisition.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
    )
    agent = _ReplicaAgent("did:test:failed-reacquisition")
    partitioned = threading.Event()

    async def partitionable(original, store, owner_id, **kwargs):
        if partitioned.is_set():
            raise RuntimeError("database partition")
        return await original(store, owner_id, **kwargs)

    _patch_heartbeat_renewal(monkeypatch, partitionable)
    try:
        registry.start()
        fenced_owner_id = registry._owner_id
        partitioned.set()
        registry._fail_closed_owner("owner lease renewal was late in the relay")

        with pytest.raises(InvocationSelfFencedError):
            await registry.register(agent, "refused-turn", 1)

        assert registry.owner_lifecycle_status == "self_fenced"
        assert registry.owner_epoch == 1
        assert registry._owner_id == fenced_owner_id
        reason = registry.owner_fence_reason
        assert reason is not None
        assert "owner lease renewal was late in the relay" in reason
        assert "re-establishment failed" in reason
        assert "RuntimeError" in reason
        assert await db.fetchall("SELECT generation_id FROM stop_active_invocations") == []

        # Once the store answers again the relay converges on its own: a
        # fenced replica is out of rotation and may receive no admissions.
        partitioned.clear()
        await _wait_for(lambda: registry.owner_lifecycle_status == "healthy")
        assert registry.owner_epoch == 2
        assert registry._owner_id != fenced_owner_id
        assert await registry.register(agent, "admitted-turn", 2)
    finally:
        partitioned.clear()
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_stale_relay_observation_cannot_fence_successor_owner(
    tmp_path, monkeypatch
):
    """A renewal of a replaced owner describes nothing its successor owns.

    The renewal was in flight when its owner was fenced. It lands during
    re-establishment, with every row missing; the successor is adopted from
    its own renewal regardless, and the stale one fences nothing.
    """

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stale-relay-owner.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    agent = _ReplicaAgent("did:test:stale-relay-owner")
    fenced_owner_id = registry._owner_id
    stale_poll_entered = threading.Event()
    release_stale_poll = threading.Event()

    async def pause_fenced_owner_poll(original, store, owner_id, **kwargs):
        if owner_id == fenced_owner_id:
            stale_poll_entered.set()
            # Holds the heartbeat thread, as a hung database call would.
            release_stale_poll.wait()
            # Every row the fenced owner held reads as lost.
            return type(await original(store, owner_id, **kwargs))((), ())
        return await original(store, owner_id, **kwargs)

    _patch_heartbeat_renewal(monkeypatch, pause_fenced_owner_poll)
    reacquisition = None
    try:
        assert await registry.register(agent, "fenced-turn", 1)
        registry.start()
        assert await asyncio.to_thread(stale_poll_entered.wait, 30)

        registry._fail_closed_owner("owner lease renewal was late in the relay")

        async def reacquire():
            async with registry._registration_lock:
                await registry._reacquire_owner_lease()

        reacquisition = asyncio.create_task(reacquire())
        await asyncio.sleep(0.1)
        assert not reacquisition.done()
        release_stale_poll.set()
        await reacquisition
        assert registry.owner_epoch == 2
        successor_owner_id = registry._owner_id
        assert successor_owner_id != fenced_owner_id

        await asyncio.sleep(0.1)
        assert registry.owner_lifecycle_status == "healthy"
        assert registry.owner_epoch == 2
        assert registry._observed_renewal.owner_id == successor_owner_id
        assert await registry.register(agent, "successor-turn", 2)
    finally:
        release_stale_poll.set()
        if reacquisition is not None:
            await asyncio.gather(reacquisition, return_exceptions=True)
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_fenced_generation_cannot_be_readmitted_by_successor(tmp_path):
    """Nested work under a fenced generation never runs under its successor."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "fenced-readmission.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    # This exercises explicit epoch fencing, not wall-clock expiry. Keep the
    # production owner lease so healthy SQLite admission reaches the actual
    # stale-generation assertions; the short poll cadence is test-only.
    registry = DistributedInvocationRegistry(store, poll_seconds=0.01)
    agent = _ReplicaAgent("did:test:fenced-readmission")
    try:
        # Re-establishment adopts the identity the heartbeat renewed.
        registry.start()
        assert await registry.register(agent, "fenced-turn", 1)
        fenced_owner_id = registry._owner_id
        fenced_generation_id = registry._by_local_generation[
            (id(agent), "fenced-turn", 1)
        ]

        registry._fail_closed_owner("owner lease renewal was late in the relay")
        async with registry._registration_lock:
            await registry._reacquire_owner_lease()
        assert registry.owner_epoch == 2
        assert registry._owner_id != fenced_owner_id

        # The fenced generation's cleanup has not run yet: a nested call with
        # the same request generation must not be admitted under a lease that
        # nothing renews and no Stop relay polls.
        with pytest.raises(InvocationSelfFencedError):
            await registry.register(agent, "fenced-turn", 1)
        assert fenced_generation_id not in registry._lease_owned_generation_ids()
        assert registry._active[fenced_generation_id].owner_id == fenced_owner_id
        assert registry.owner_lifecycle_status == "healthy"

        # Unrelated new work is admitted under the successor.
        assert await registry.register(agent, "successor-turn", 1)
        successor_generation_id = registry._by_local_generation[
            (id(agent), "successor-turn", 1)
        ]
        assert registry._lease_owned_generation_ids() == (successor_generation_id,)
        # A repeat admission under the current owner stays idempotent.
        assert await registry.register(agent, "successor-turn", 1)
    finally:
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_abandoned_cleanup_preserves_indeterminate_generation(tmp_path):
    """ABANDONED is uncertainty, never evidence that remote work stopped."""

    first_db, second_db, store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _PublicTurnReplicaAgent("did:test:abandoned-generation")
    replica_a.attach(agent)
    try:
        generation = agent.register_active_request("abandoned-turn")
        assert await agent.await_durable_request_admission("abandoned-turn")
        generation_id = replica_a._by_local_generation[
            (id(agent), "abandoned-turn", generation)
        ]
        with invocation_scope("abandoned-turn"):
            async with agent._turn_lifecycle() as public_turn_id:
                pass
        ticket = await replica_b.request_turn(agent.agent_id, "abandoned-turn")

        agent._cleanup_cancelled_request(
            "abandoned-turn",
            disposition=RequestCompletionDisposition.ABANDONED,
        )
        for _ in range(100):
            unresolved = await first_db.fetchone(
                "SELECT generation_id FROM stop_unresolved_invocations "
                "WHERE generation_id = ?",
                (generation_id,),
            )
            if unresolved is not None:
                break
            await asyncio.sleep(0.01)

        assert unresolved == (generation_id,)
        public_ticket = await replica_b.request_public_turn(
            agent.agent_id,
            public_turn_id,
        )
        assert public_ticket.generation_ids == (generation_id,)
        assert (
            await replica_b.wait_for_stop(public_ticket, timeout_seconds=0.02)
            is StopDisposition.UNREACHABLE
        )
        assert (
            await replica_b.wait_for_stop(ticket, timeout_seconds=0.02)
            is StopDisposition.UNREACHABLE
        )

        # Process teardown may release a healthy owner, but it cannot rewrite
        # an indeterminate generation into proof of completion.
        await replica_a.close()
        assert await store.remaining(ticket.generation_ids)
        assert (
            await replica_b.wait_for_stop(ticket, timeout_seconds=0.02)
            is StopDisposition.UNREACHABLE
        )
    finally:
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_registry_close_preserves_unsettled_generation(tmp_path):
    """Owner teardown cannot manufacture completion for still-live work."""

    first_db, second_db, store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _ReplicaAgent("did:test:closing-owner")
    try:
        assert await replica_a.register(agent, "unsettled-turn", 1)
        ticket = await replica_b.request_turn(agent.agent_id, "unsettled-turn")

        await replica_a.close()

        assert await store.remaining(ticket.generation_ids)
        assert (
            await replica_b.wait_for_stop(ticket, timeout_seconds=0.02)
            is StopDisposition.UNREACHABLE
        )
    finally:
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_registry_close_drains_queued_completed_settlement(tmp_path):
    """Shutdown cannot turn a known completion into unresolved work."""

    first_db, second_db, store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _ReplicaAgent("did:test:completed-before-close")
    try:
        assert await replica_a.register(agent, "completed-turn", 1)
        ticket = await replica_b.request_turn(agent.agent_id, "completed-turn")

        replica_a.complete_soon(agent, "completed-turn", 1)
        await replica_a.close()

        assert await store.remaining(ticket.generation_ids) == ()
        assert (
            await replica_b.wait_for_stop(ticket, timeout_seconds=0.02)
            is StopDisposition.STOPPED
        )
    finally:
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_owner", ["fenced", "current"])
async def test_registry_close_abandons_each_owner_epoch_independently(
    tmp_path, failing_owner
):
    """One epoch's abandonment failure cannot skip another's rows (#3342)."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "independent-abandon.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
    )
    agent = _ReplicaAgent("did:test:independent-abandon")
    original_abandon_owner = store.abandon_owner
    try:
        # Re-establishment adopts the identity the heartbeat renewed.
        registry.start()
        assert await registry.register(agent, "fenced-turn", 1)
        fenced_owner_id = registry._owner_id
        fenced_generation_id = registry._by_local_generation[
            (id(agent), "fenced-turn", 1)
        ]
        registry._fail_closed_owner("owner lease renewal was late in the relay")
        async with registry._registration_lock:
            await registry._reacquire_owner_lease()
        assert await registry.register(agent, "current-turn", 1)
        current_owner_id = registry._owner_id
        current_generation_id = registry._by_local_generation[
            (id(agent), "current-turn", 1)
        ]
        assert current_owner_id != fenced_owner_id

        failing_owner_id, failing_generation_id, surviving_generation_id = (
            (fenced_owner_id, fenced_generation_id, current_generation_id)
            if failing_owner == "fenced"
            else (current_owner_id, current_generation_id, fenced_generation_id)
        )
        attempted = []

        async def fail_one_owner(owner_id):
            attempted.append(owner_id)
            if owner_id == failing_owner_id:
                raise RuntimeError("abandonment write failed")
            await original_abandon_owner(owner_id)

        store.abandon_owner = fail_one_owner
        await registry.close()

        # The current owner is attempted first; every owner is attempted.
        assert attempted[0] == current_owner_id
        assert sorted(attempted) == sorted({current_owner_id, fenced_owner_id})
        unresolved = await db.fetchall(
            "SELECT generation_id FROM stop_unresolved_invocations"
        )
        assert unresolved == [(surviving_generation_id,)]
        # The failed owner's row stays active for reap_expired() to retire.
        active = await db.fetchall(
            "SELECT generation_id FROM stop_active_invocations"
        )
        assert active == [(failing_generation_id,)]
    finally:
        store.abandon_owner = original_abandon_owner
        await registry.close()
        await db.close()


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_registry_close_hung_current_owner_cannot_starve_fenced_owner(
    tmp_path, monkeypatch
):
    """A current-owner abandon that hangs still leaves fenced epochs an attempt.

    Sequential attempts under one deadline let a hang that neither raises nor
    returns consume the whole budget, so every later owner reached the loop
    with no time left and was skipped (#3345).
    """

    from kestrel_sovereign.stop import invocation as invocation_module
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    monkeypatch.setattr(invocation_module, "_DEFAULT_CLOSE_DRAIN_SECONDS", 0.5)
    db = await AsyncDatabase.sqlite(str(tmp_path / "hung-abandon.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
    )
    agent = _ReplicaAgent("did:test:hung-abandon")
    original_abandon_owner = store.abandon_owner
    try:
        # Re-establishment adopts the identity the heartbeat renewed.
        registry.start()
        assert await registry.register(agent, "fenced-turn", 1)
        fenced_owner_id = registry._owner_id
        fenced_generation_id = registry._by_local_generation[
            (id(agent), "fenced-turn", 1)
        ]
        registry._fail_closed_owner("owner lease renewal was late in the relay")
        async with registry._registration_lock:
            await registry._reacquire_owner_lease()
        assert await registry.register(agent, "current-turn", 1)
        current_owner_id = registry._owner_id
        current_generation_id = registry._by_local_generation[
            (id(agent), "current-turn", 1)
        ]
        assert current_owner_id != fenced_owner_id

        attempted = []

        async def hang_current_owner(owner_id):
            attempted.append(owner_id)
            if owner_id == current_owner_id:
                await asyncio.Event().wait()      # hangs, never raises
            await original_abandon_owner(owner_id)

        store.abandon_owner = hang_current_owner
        loop = asyncio.get_running_loop()
        started = loop.time()
        await registry.close()
        elapsed = loop.time() - started

        assert elapsed < 45, f"close() was not bounded ({elapsed:.1f}s)"
        assert attempted[0] == current_owner_id
        assert sorted(attempted) == sorted({current_owner_id, fenced_owner_id})
        unresolved = await db.fetchall(
            "SELECT generation_id FROM stop_unresolved_invocations"
        )
        assert unresolved == [(fenced_generation_id,)]
        # The hung owner's row stays active for reap_expired() to retire.
        active = await db.fetchall(
            "SELECT generation_id FROM stop_active_invocations"
        )
        assert active == [(current_generation_id,)]
    finally:
        store.abandon_owner = original_abandon_owner
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_idle_registry_starts_a_fresh_owner_lease_for_later_work(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "idle-owner-lease.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    agent = _ReplicaAgent("did:test:idle-agent")
    try:
        assert await registry.register(agent, "first-turn", 1)
        registry.complete_soon(agent, "first-turn", 1)
        for _ in range(100):
            if not registry._active:
                break
            await asyncio.sleep(0.01)
        assert registry._active == {}
        assert registry._renewed_at == {}

        await asyncio.sleep(_PAST_HEALTHY_LEASE_SECONDS)

        assert await registry.register(agent, "later-turn", 2)
        assert registry._lease_lost is False
    finally:
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_single_row_admission_does_not_refresh_owner_wide_lease(tmp_path):
    """A new row cannot renew older rows that register did not heartbeat."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "owner-wide-lease.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=2 * _HEALTHY_LEASE_SECONDS,
    )
    agent = _ReplicaAgent("did:test:owner-wide-lease")
    try:
        assert await registry.register(agent, "older-turn", 1)
        older_generation_id = registry._by_local_generation[
            (id(agent), "older-turn", 1)
        ]
        # Leave exactly one healthy lease of the older row's lease: enough for
        # the newer admission's insert, which must not refresh it.
        registry._renewed_at[older_generation_id] = (
            time.monotonic() - _HEALTHY_LEASE_SECONDS
        )

        assert await registry.register(agent, "newer-turn", 2)
        await asyncio.sleep(_PAST_HEALTHY_LEASE_SECONDS)

        with pytest.raises(InvocationSelfFencedError):
            await registry.register(agent, "third-turn", 3)
        assert registry._lease_lost is True
    finally:
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_registration_that_outlasts_existing_owner_lease_self_fences(
    tmp_path,
):
    """A slow insert cannot revive an owner whose prior lease expired."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "admission-lease-race.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    agent = _ReplicaAgent("did:test:admission-lease-race")
    original_register = store.register
    inserted = asyncio.Event()
    release_insert = asyncio.Event()

    try:
        assert await registry.register(agent, "older-turn", 1)
        older_generation_id = registry._by_local_generation[
            (id(agent), "older-turn", 1)
        ]

        async def delayed_register(**kwargs):
            admitted = await original_register(**kwargs)
            inserted.set()
            await release_insert.wait()
            return admitted

        store.register = delayed_register
        admission = asyncio.create_task(
            registry.register(agent, "provisional-turn", 2)
        )
        await asyncio.wait_for(inserted.wait(), timeout=1)
        await asyncio.sleep(_PAST_HEALTHY_LEASE_SECONDS)
        release_insert.set()

        with pytest.raises(InvocationSelfFencedError):
            await admission
        assert registry._lease_lost is True

        for _ in range(100):
            rows = await db.fetchall(
                "SELECT generation_id FROM stop_active_invocations "
                "WHERE owner_id = ?",
                (registry._owner_id,),
            )
            if len(rows) == 1:
                break
            await asyncio.sleep(0.01)
        assert rows == [(older_generation_id,)]
    finally:
        release_insert.set()
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_first_registration_rejects_row_reaped_during_delayed_reply(
    tmp_path,
):
    """An idle owner cannot derive a fresh lease from a late SQL reply."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    path = tmp_path / "first-admission-lease-race.db"
    owner_db = await AsyncDatabase.sqlite(str(path))
    peer_db = await AsyncDatabase.sqlite(str(path))
    owner_store = DistributedInvocationStore(owner_db)
    peer_store = DistributedInvocationStore(peer_db)
    await owner_store.ensure_schema()
    registry = DistributedInvocationRegistry(
        owner_store,
        poll_seconds=0.01,
        owner_lease_seconds=0.03,
    )
    agent = _ReplicaAgent("did:test:first-admission-lease-race")
    original_register = owner_store.register
    inserted = asyncio.Event()
    release_reply = asyncio.Event()

    async def delay_committed_reply(**kwargs):
        admitted = await original_register(**kwargs)
        inserted.set()
        await release_reply.wait()
        return admitted

    owner_store.register = delay_committed_reply
    admission = asyncio.create_task(registry.register(agent, "first-turn", 1))
    try:
        await asyncio.wait_for(inserted.wait(), timeout=1)
        ticket = await peer_store.mark_turn(agent.agent_id, "first-turn")
        await asyncio.sleep(0.04)
        assert await peer_store.reap_expired(
            ticket.generation_ids,
            lease_seconds=0.03,
        ) == ticket.generation_ids
        release_reply.set()

        with pytest.raises(InvocationSelfFencedError):
            await admission
        assert registry._lease_lost is True
        for _ in range(100):
            if not await owner_store.remaining(ticket.generation_ids):
                break
            await asyncio.sleep(0.01)
        assert await owner_store.remaining(ticket.generation_ids) == ()
    finally:
        release_reply.set()
        await asyncio.gather(admission, return_exceptions=True)
        await registry.close()
        await owner_db.close()
        await peer_db.close()


@pytest.mark.asyncio
async def test_public_turn_binding_rejects_expired_local_owner_lease(tmp_path):
    """Waiting for the conversation lock cannot outlive request ownership."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "binding-expired-lease.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    agent = _ReplicaAgent("did:test:binding-expired-lease")
    try:
        assert await registry.register(agent, "private-request", 1)
        await asyncio.sleep(_PAST_HEALTHY_LEASE_SECONDS)

        with pytest.raises(InvocationSelfFencedError):
            await registry.bind_public_turn(
                agent,
                "public-turn",
                "private-request",
                1,
            )
        assert registry._lease_lost is True
        row = await db.fetchone(
            "SELECT public_turn_digest FROM stop_active_invocations"
        )
        assert row == (None,)
    finally:
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_public_turn_binding_rejects_lease_expiring_during_sql(tmp_path):
    """A slow binding reply cannot authorize cognition after lease expiry."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "binding-reply-race.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    agent = _ReplicaAgent("did:test:binding-reply-race")
    original_bind = store.bind_public_turn
    bound = asyncio.Event()
    release_reply = asyncio.Event()

    async def delay_bound_reply(**kwargs):
        admitted = await original_bind(**kwargs)
        bound.set()
        await release_reply.wait()
        return admitted

    store.bind_public_turn = delay_bound_reply
    try:
        assert await registry.register(agent, "private-request", 1)
        binding = asyncio.create_task(
            registry.bind_public_turn(
                agent,
                "public-turn",
                "private-request",
                1,
            )
        )
        await asyncio.wait_for(bound.wait(), timeout=1)
        await asyncio.sleep(_PAST_HEALTHY_LEASE_SECONDS)
        release_reply.set()

        with pytest.raises(InvocationSelfFencedError):
            await binding
        assert registry._lease_lost is True
    finally:
        release_reply.set()
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_relay_compares_only_inventory_captured_before_poll(
    tmp_path, monkeypatch
):
    """A row admitted after a renewal's snapshot cannot look lease-lost."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "relay-admission-race.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=1.0,
    )
    agent = _ReplicaAgent("did:test:relay-admission-race")
    pause = threading.Event()
    snapshot_taken = threading.Event()
    release_snapshot = threading.Event()

    async def pause_after_snapshot(original, store, owner_id, **kwargs):
        result = await original(store, owner_id, **kwargs)
        if pause.is_set():
            pause.clear()
            snapshot_taken.set()
            release_snapshot.wait()
        return result

    _patch_heartbeat_renewal(monkeypatch, pause_after_snapshot)
    try:
        assert await registry.register(agent, "older-turn", 1)
        registry.start()
        pause.set()
        # Generous on purpose: this waits for a real thread to reach a
        # barrier, and under `-n auto` scheduling delay is the only thing a
        # short budget would measure. A genuine failure never sets it at all.
        assert await asyncio.to_thread(snapshot_taken.wait, 30)

        assert await registry.register(agent, "newer-turn", 2)
        newer_generation_id = registry._by_local_generation[
            (id(agent), "newer-turn", 2)
        ]
        release_snapshot.set()
        await asyncio.sleep(0.05)

        assert registry._lease_lost is False
        assert newer_generation_id in registry._lease_owned_generation_ids()
    finally:
        release_snapshot.set()
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_relay_excludes_rows_completed_before_poll_snapshot(
    tmp_path, monkeypatch
):
    """A captured row that completes before a renewal is not lease-lost."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "relay-completion-race.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=1.0,
    )
    agent = _ReplicaAgent("did:test:relay-completion-race")
    pause = threading.Event()
    poll_entered = threading.Event()
    release_poll = threading.Event()

    async def pause_before_snapshot(original, store, owner_id, **kwargs):
        if pause.is_set():
            pause.clear()
            poll_entered.set()
            release_poll.wait()
        return await original(store, owner_id, **kwargs)

    _patch_heartbeat_renewal(monkeypatch, pause_before_snapshot)
    try:
        assert await registry.register(agent, "completing-turn", 1)
        assert await registry.register(agent, "unrelated-turn", 2)
        completing_generation_id = registry._by_local_generation[
            (id(agent), "completing-turn", 1)
        ]
        unrelated_generation_id = registry._by_local_generation[
            (id(agent), "unrelated-turn", 2)
        ]
        registry.start()
        pause.set()
        assert await asyncio.to_thread(poll_entered.wait, 30)

        registry.complete_soon(agent, "completing-turn", 1)
        for _ in range(100):
            if completing_generation_id not in registry._active:
                break
            await asyncio.sleep(0.01)
        assert completing_generation_id not in registry._active

        release_poll.set()
        await asyncio.sleep(0.05)

        assert registry._lease_lost is False
        assert unrelated_generation_id in registry._active
    finally:
        release_poll.set()
        await registry.close()
        await db.close()


async def _first_owner_fence(caplog) -> str:
    """The first ``Distributed Stop owner FENCED`` log message."""
    for _ in range(3000):
        for record in caplog.records:
            message = record.getMessage()
            if "Distributed Stop owner FENCED" in message:
                return message
        await asyncio.sleep(0.01)
    raise AssertionError("the Stop owner was never fenced")


@pytest.mark.asyncio
async def test_heartbeat_reports_a_lost_generation_by_name(tmp_path, caplog):
    """A durable row lost while renewals are current is named as lost."""
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    caplog.set_level(logging.ERROR, logger="kestrel_sovereign.stop.invocation")
    db = await AsyncDatabase.sqlite(str(tmp_path / "relay-lost-row.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(store, poll_seconds=0.05)
    agent = _ReplicaAgent("did:test:relay-lost-row")
    try:
        assert await registry.register(agent, "reaped-turn", 1)
        generation_id = registry._by_local_generation[
            (id(agent), "reaped-turn", 1)
        ]
        registry.start()
        await db.execute_commit(
            "DELETE FROM stop_active_invocations WHERE generation_id = ?",
            (generation_id,),
        )

        message = await _first_owner_fence(caplog)

        assert "durable generation was lost" in message
        # T7 (#4081): an ABSENT row still fences, and is named as removed.
        assert "found it removed" in message
        assert "not renewed" not in message
    finally:
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_late_heartbeat_renewal_names_how_long_it_has_taken(
    tmp_path, caplog, monkeypatch
):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    caplog.set_level(logging.ERROR, logger="kestrel_sovereign.stop.invocation")
    db = await AsyncDatabase.sqlite(str(tmp_path / "relay-late-renewal.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.05,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    agent = _ReplicaAgent("did:test:relay-late-renewal")
    release = threading.Event()

    async def late_poll(original, store, owner_id, **kwargs):
        release.wait(timeout=30)
        return await original(store, owner_id, **kwargs)

    _patch_heartbeat_renewal(monkeypatch, late_poll)
    try:
        assert await registry.register(agent, "late-turn", 1)
        registry.start()

        message = await _first_owner_fence(caplog)

        lapsed = re.search(
            r"owner lease not renewed for ([0-9.]+) s \(lease is ([0-9.]+) s\): "
            r"its renewal has been in flight for ([0-9.]+) s",
            message,
        )
        assert lapsed is not None, message
        assert float(lapsed.group(1)) >= _HEALTHY_LEASE_SECONDS
        assert float(lapsed.group(2)) == _HEALTHY_LEASE_SECONDS
    finally:
        release.set()
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_durable_completion_is_excluded_from_relay_inventory(tmp_path):
    """A committed deletion cannot falsely fence unrelated active work."""

    first_db, second_db, store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _ReplicaAgent("did:test:completion-inventory")
    replica_a.attach(agent)
    original_settle = store.settle
    deletion_committed = asyncio.Event()
    release_completion = asyncio.Event()

    async def pause_after_durable_delete(generation_id, owner_id, disposition, **kwargs):
        await original_settle(generation_id, owner_id, disposition, **kwargs)
        deletion_committed.set()
        await release_completion.wait()

    store.settle = pause_after_durable_delete
    try:
        assert await replica_a.register(agent, "completing-turn", 1)
        assert await replica_a.register(agent, "unrelated-turn", 2)
        unrelated_generation_id = replica_a._by_local_generation[
            (id(agent), "unrelated-turn", 2)
        ]

        replica_a.complete_soon(agent, "completing-turn", 1)
        # Bounded so a real failure to commit is reported as itself rather
        # than as the whole test hitting the global pytest ceiling.
        await asyncio.wait_for(deletion_committed.wait(), timeout=30)
        await asyncio.sleep(0.05)

        assert replica_a._lease_lost is False
        assert unrelated_generation_id in replica_a._active
    finally:
        release_completion.set()
        store.settle = original_settle
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_transient_completion_failure_is_retried_until_row_is_removed(
    tmp_path,
):
    first_db, second_db, store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _ReplicaAgent("did:test:retry-completion-agent")
    replica_a.attach(agent)
    original_settle = store.settle
    attempts = 0

    async def flaky_complete(generation_id, owner_id, disposition, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient database outage")
        await original_settle(generation_id, owner_id, disposition, **kwargs)

    store.settle = flaky_complete
    try:
        assert await replica_a.register(agent, "retry-completion-turn", 1)
        generation_id = replica_a._by_local_generation[
            (id(agent), "retry-completion-turn", 1)
        ]

        replica_a.complete_soon(agent, "retry-completion-turn", 1)
        for _ in range(100):
            if generation_id not in replica_a._active:
                break
            await asyncio.sleep(0.01)

        assert attempts == 2
        assert generation_id not in replica_a._active
        assert await store.remaining((generation_id,)) == ()
    finally:
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_lease_loss_after_insert_retries_provisional_generation_cleanup(
    tmp_path,
):
    """A published row remains locally owned until durable deletion succeeds."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "provisional-cleanup.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(store, poll_seconds=0.01)
    agent = _ReplicaAgent("did:test:provisional-cleanup")
    original_register = store.register
    original_settle = store.settle
    attempts = 0

    async def lose_lease_after_insert(**kwargs):
        admitted = await original_register(**kwargs)
        registry._lease_lost = True
        return admitted

    async def flaky_complete(generation_id, owner_id, disposition, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient database outage")
        await original_settle(generation_id, owner_id, disposition, **kwargs)

    store.register = lose_lease_after_insert
    store.settle = flaky_complete
    try:
        with pytest.raises(InvocationSelfFencedError):
            await registry.register(agent, "provisional-turn", 1)
        for _ in range(100):
            rows = await db.fetchall(
                "SELECT generation_id FROM stop_active_invocations"
            )
            if not rows and not registry._active:
                break
            await asyncio.sleep(0.01)

        assert attempts == 2
        assert rows == []
        assert registry._active == {}
        assert registry._by_local_generation == {}
    finally:
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_public_turn_receipt_does_not_fence_same_named_request_id(tmp_path):
    """Public turn and private request addresses occupy separate namespaces."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "address-namespaces.db"))
    try:
        store = DistributedInvocationStore(db)
        await store.ensure_schema()
        request = StopRequest(
            scope=StopScope.TURN,
            actor_id="did:test:operator",
            target="shared-address",
            target_agent_id="did:test:shared-agent",
            correlation_id="public-turn-stop",
            target_is_turn_id=True,
        )
        await StopReceiptStore(db).persist(
            request,
            (
                StopOutcome(
                    scope=StopScope.TURN,
                    requested_target=request.target,
                    resolved_target="private-request",
                    agent_id="did:test:shared-agent",
                    disposition=StopDisposition.ALREADY_COMPLETE,
                    correlation_id=request.correlation_id,
                ),
            ),
            door=StopDoor.AGENT,
        )

        assert await store.register(
            generation_id="direct-request-generation",
            agent_id="did:test:shared-agent",
            turn_id="shared-address",
            owner_id="direct-request-owner",
            request_generation=1,
        )
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_exact_generation_stop_does_not_cancel_or_fence_reused_request(
    tmp_path,
):
    """A captured public-turn generation stays narrower than its request ID."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "exact-generation.db"))
    try:
        store = DistributedInvocationStore(db)
        await store.ensure_schema()
        common = {
            "agent_id": "did:test:reused-request",
            "turn_id": "reused-request",
            "owner_id": "request-owner",
        }
        assert await store.register(
            generation_id="generation-one",
            request_generation=1,
            **common,
        )
        assert await store.register(
            generation_id="generation-two",
            request_generation=2,
            **common,
        )
        assert await store.bind_public_turn(
            generation_id="generation-one",
            owner_id=common["owner_id"],
            agent_id=common["agent_id"],
            turn_id="public-generation-one",
        )

        ticket = await store.mark_public_turn(
            common["agent_id"],
            "public-generation-one",
        )
        rows = await db.fetchall(
            "SELECT generation_id, stop_requested "
            "FROM stop_active_invocations ORDER BY generation_id"
        )

        assert ticket.generation_ids == ("generation-one",)
        assert rows == [
            ("generation-one", 1),
            ("generation-two", 0),
        ]
        await store.complete("generation-one", common["owner_id"])
        assert await store.register(
            generation_id="generation-three",
            request_generation=3,
            **common,
        )
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_public_turn_stop_selects_its_durable_uuid_across_replicas(tmp_path):
    """Replica-local integer generations cannot identify distributed work."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "public-turn-uuid.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    agent_id = "did:test:public-turn-uuid"
    try:
        # Both replicas legitimately start at local generation 1 and receive
        # the same caller retry ID. Only the server-owned durable UUID can
        # distinguish the public turns they actually created.
        assert await store.register(
            generation_id="durable-generation-a",
            agent_id=agent_id,
            turn_id="shared-request-id",
            owner_id="replica-a",
            request_generation=1,
        )
        assert await store.register(
            generation_id="durable-generation-b",
            agent_id=agent_id,
            turn_id="shared-request-id",
            owner_id="replica-b",
            request_generation=1,
        )
        assert await store.bind_public_turn(
            generation_id="durable-generation-a",
            owner_id="replica-a",
            agent_id=agent_id,
            turn_id="public-turn-a",
        )
        assert await store.bind_public_turn(
            generation_id="durable-generation-b",
            owner_id="replica-b",
            agent_id=agent_id,
            turn_id="public-turn-b",
        )

        ticket = await store.mark_public_turn(agent_id, "public-turn-a")
        rows = await db.fetchall(
            "SELECT generation_id, stop_requested "
            "FROM stop_active_invocations ORDER BY generation_id"
        )

        assert ticket.generation_ids == ("durable-generation-a",)
        assert rows == [
            ("durable-generation-a", 1),
            ("durable-generation-b", 0),
        ]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_distributed_store_preserves_whitespace_only_request_id(tmp_path):
    """Durable Stop accepts every opaque ID accepted by invocation entry."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "opaque-request-id.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    try:
        assert await store.register(
            generation_id="opaque-request-generation",
            agent_id="did:test:opaque-request",
            turn_id=" ",
            owner_id="opaque-request-owner",
            request_generation=1,
        )
        ticket = await store.mark_turn("did:test:opaque-request", " ")
        assert ticket.generation_ids == ("opaque-request-generation",)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_existing_distributed_schema_gains_public_turn_binding(tmp_path):
    """An additive migration upgrades databases created before the binding."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "legacy-stop-schema.db"))
    try:
        await db.execute(
            "CREATE TABLE stop_active_invocations ("
            "generation_id TEXT NOT NULL PRIMARY KEY, "
            "agent_id TEXT NOT NULL, turn_digest TEXT NOT NULL, "
            "request_generation INTEGER NOT NULL, owner_id TEXT NOT NULL, "
            "stop_requested INTEGER NOT NULL DEFAULT 0, "
            "registered_at TEXT NOT NULL, heartbeat_at TEXT NOT NULL)"
        )
        await db.execute(
            "CREATE TABLE stop_unresolved_invocations ("
            "generation_id TEXT NOT NULL PRIMARY KEY, "
            "agent_id TEXT NOT NULL, turn_digest TEXT NOT NULL, "
            "request_generation INTEGER NOT NULL, owner_id TEXT NOT NULL, "
            "expired_at TEXT NOT NULL)"
        )

        store = DistributedInvocationStore(db)
        await store.ensure_schema()
        active_columns = {
            str(row[1])
            for row in await db.fetchall(
                "PRAGMA table_info(stop_active_invocations)"
            )
        }
        unresolved_columns = {
            str(row[1])
            for row in await db.fetchall(
                "PRAGMA table_info(stop_unresolved_invocations)"
            )
        }

        assert "public_turn_digest" in active_columns
        assert "public_turn_digest" in unresolved_columns
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_distributed_relay_cancels_only_ticketed_local_generation(tmp_path):
    """Relay delivery must retain the generation selected by mark_turn."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "relay-generation.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(store, poll_seconds=0.01)
    agent = _ReplicaAgent("did:test:relay-generation")
    agent.cancel_current_request = MagicMock(return_value=True)
    try:
        assert await registry.register(agent, "reused-request", 1)
        assert await registry.register(agent, "reused-request", 2)
        assert await registry.bind_public_turn(
            agent,
            "public-generation-one",
            "reused-request",
            1,
        )
        await store.mark_public_turn(
            agent.agent_id,
            "public-generation-one",
        )
        registry.start()
        for _ in range(100):
            if agent.cancel_current_request.called:
                break
            await asyncio.sleep(0.01)

        agent.cancel_current_request.assert_called_once_with(
            request_id="reused-request",
            generation=1,
        )
    finally:
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_acknowledged_receipt_fences_direct_non_http_invocation(tmp_path):
    first_db, second_db, _store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    request = StopRequest(
        scope=StopScope.TURN,
        actor_id="did:test:operator",
        target="durably-stopped-turn",
        target_agent_id="did:test:shared-agent",
        correlation_id="prior-stop-operation",
    )
    await StopReceiptStore(first_db).persist(
        request,
        (
            StopOutcome(
                scope=StopScope.TURN,
                requested_target=request.target,
                resolved_target=request.target,
                agent_id="did:test:shared-agent",
                disposition=StopDisposition.ALREADY_COMPLETE,
                correlation_id=request.correlation_id,
            ),
        ),
        door=StopDoor.AGENT,
    )
    agent = _ReplicaAgent("did:test:shared-agent")
    replica_a.attach(agent)
    try:
        agent.register_active_request("durably-stopped-turn")
        assert (
            await agent.await_durable_request_admission("durably-stopped-turn") is False
        )
        agent._cleanup_cancelled_request("durably-stopped-turn")
    finally:
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_close_is_bounded_when_a_completion_never_settles(tmp_path):
    """Teardown cannot wait forever on a settle that hangs.

    ``close()`` joined ``_cleanup_tasks`` with a bare ``while tasks:`` loop.
    The completion retry only consults ``_closing`` on its EXCEPTION path, so
    a ``settle`` that hangs rather than raises never reaches that check and the
    join never terminates — in the server's shutdown phases, which are
    deliberately resistant to cancellation. Surfaced by CI on a 2-core runner,
    where it burned the whole per-test ceiling twice.
    """
    first_db, second_db, store, replica_a, replica_b = await _shared_registries(
        tmp_path
    )
    agent = _ReplicaAgent("did:test:close-bounded")
    replica_a.attach(agent)
    original_settle = store.settle
    settle_entered = asyncio.Event()
    settle_release = asyncio.Event()
    completion = None

    async def never_settles(generation_id, owner_id, disposition, **kwargs):
        settle_entered.set()
        await settle_release.wait()
        return await original_settle(generation_id, owner_id, disposition, **kwargs)

    store.settle = never_settles
    try:
        assert await replica_a.register(agent, "wedged-turn", 1)
        replica_a.complete_soon(agent, "wedged-turn", 1)
        (completion,) = tuple(replica_a._cleanup_tasks)
        await asyncio.wait_for(settle_entered.wait(), timeout=30)

        loop = asyncio.get_running_loop()
        started = loop.time()
        with pytest.raises(TimeoutError) as incomplete:
            await replica_a.close()
        elapsed = loop.time() - started

        assert elapsed < 45, f"close() was not bounded ({elapsed:.1f}s)"
        assert not completion.done()
        assert is_execution_control_error(incomplete.value)
        assert (replica_a, completion) in execution_cleanup_debts(incomplete.value)
    finally:
        store.settle = original_settle
        settle_release.set()
        if completion is not None:
            assert (await await_owned_task(completion)).error is None
        await replica_a.close()
        await replica_b.close()
        await first_db.close()
        await second_db.close()


# ---------------------------------------------------------------------------
# A clock discontinuity: the database's wall clock moves, the monotonic clock
# does not (#4081). A host that sleeps (on macOS a thermal-emergency sleep,
# even under a caffeinate assertion) stops ``time.monotonic()`` while the wall
# clock every heartbeat is judged by keeps running, so a renewal on waking
# finds every row past the lease cutoff although the owner renewed it moments
# before by its own clock.
# ---------------------------------------------------------------------------

# The production lease: a clock-jump test's own pauses stay far inside it, so
# only the jump can move a row past the cutoff.
_JUMP_LEASE_SECONDS = 2.0
_GAPS = (
    r"between the last two observed renewals the wall clock moved "
    r"([+-][0-9.]+) s and the monotonic clock ([+-][0-9.]+) s"
)


class _RenewalGate:
    """Park the owner heartbeat's renewals before they begin, then release them.

    Every renewal passes through :func:`_patch_heartbeat_renewal`. While the
    gate is closed a renewal waits at entry, before its transaction, so the
    test can change the Stop database without contending for it. ``finished``
    is set by the first renewal to finish after the gate opens.
    """

    def __init__(self, monkeypatch):
        self._open = threading.Event()
        self._open.set()
        self.parked = threading.Event()
        self.finished = threading.Event()
        self._released = False
        _patch_heartbeat_renewal(monkeypatch, self._renew)

    async def _renew(self, original, store, owner_id, **kwargs):
        released = False
        if not self._open.is_set():
            self.parked.set()
            assert self._open.wait(timeout=30)
            released = True
        result = await original(store, owner_id, **kwargs)
        if released:
            self.finished.set()
        return result

    async def close(self) -> None:
        self.parked.clear()
        self.finished.clear()
        self._open.clear()
        assert await asyncio.to_thread(self.parked.wait, 30)

    def open(self) -> None:
        self._open.set()


async def _jump_database_clock(monkeypatch, db, seconds: float) -> None:
    """Move the Stop database's wall clock forward by ``seconds``.

    A SQLite connection's clock is the operating system's, and it cannot be
    replaced: overriding the built-in ``strftime`` with ``create_function``
    has no effect (measured on SQLite 3.50.4). So the jump is made where the
    clock is read. Every stored heartbeat moves back by ``seconds``, which is
    what each statement-clock comparison sees after a forward jump, and the
    renewal's once-per-transaction clock reading moves forward by the same
    amount, for the rest of the test. A renewal writes its reading, so the
    rows it renews carry the jumped clock; a row anything else writes after
    the jump would not, and these tests write none.
    """

    import kestrel_sovereign.stop.invocation as invocation_module
    from datetime import timedelta

    await db.execute_commit(
        "UPDATE stop_active_invocations SET heartbeat_at = "
        "strftime('%Y-%m-%dT%H:%M:%f+00:00', heartbeat_at, ?)",
        (f"-{seconds} seconds",),
    )
    read_clock = invocation_module.database_clock

    async def jumped(database):
        return await read_clock(database) + timedelta(seconds=seconds)

    monkeypatch.setattr(invocation_module, "database_clock", jumped)


async def _sleeping_owner(tmp_path, monkeypatch, *, lease_seconds):
    """A started registry with one in-flight turn and a gate on its renewals."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "clock-jump.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store, poll_seconds=0.02, owner_lease_seconds=lease_seconds
    )
    agent = _SelfFencingReplicaAgent("did:test:clock-jump")
    registry.attach(agent)
    gate = _RenewalGate(monkeypatch)
    turn = asyncio.create_task(agent.run_turn("sleeping-turn"))
    await asyncio.wait_for(agent.operation_started.wait(), timeout=10)
    (generation_id,) = tuple(registry._active)
    registry.start()
    # Two observed renewals, so a fence can name the clocks' gaps.
    await _wait_for(lambda: registry._clock_gaps is not None)
    return db, store, registry, agent, gate, turn, generation_id


def _revival_warnings(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith(
            "Distributed Stop owner lease revived"
        )
    ]


async def _close_sleeping_owner(registry, agent, turn, db, *others) -> None:
    agent.release_operation.set()
    await asyncio.gather(turn, return_exceptions=True)
    await registry.close()
    await db.close()
    for other in others:
        await other.close()


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.parametrize("jump_seconds", [5.0, 900.0])
async def test_a_clock_discontinuity_revives_the_owner_rows_without_fencing(
    tmp_path, monkeypatch, caplog, jump_seconds
):
    """T1: the wall clock jumps, the monotonic clock does not; nothing fences.

    The row is past the cutoff only by the wall clock. Its owner's monotonic
    lease holds, no Stop marked it and it has no unresolved record, so the
    renewal revives it by compare-and-swap, logs both gaps, and the turn runs
    to its end. 900 s is the length of the host sleeps that fenced on
    2026-11-28.
    """

    caplog.set_level(logging.WARNING, logger="kestrel_sovereign.stop.invocation")
    db, _store, registry, agent, gate, turn, generation_id = await _sleeping_owner(
        tmp_path, monkeypatch, lease_seconds=_JUMP_LEASE_SECONDS
    )
    try:
        await gate.close()
        await _jump_database_clock(monkeypatch, db, jump_seconds)
        (stale,) = await db.fetchone(
            "SELECT heartbeat_at FROM stop_active_invocations "
            "WHERE generation_id = ?",
            (generation_id,),
        )
        gate.open()
        await _wait_for(lambda: bool(_revival_warnings(caplog)))
        # Let the registry observe renewals made after the revival.
        await asyncio.sleep(0.2)

        assert registry._lease_lost is False, registry.owner_fence_reason
        (renewed,) = await db.fetchone(
            "SELECT heartbeat_at FROM stop_active_invocations "
            "WHERE generation_id = ?",
            (generation_id,),
        )
        assert renewed != stale
        (warning,) = _revival_warnings(caplog)
        gaps = re.search(
            r"Since the heartbeat's previous renewal the wall clock moved "
            r"\+([0-9.]+) s and the monotonic clock \+([0-9.]+) s: "
            r"clock discontinuity\.$",
            warning,
        )
        assert gaps is not None, warning
        assert float(gaps.group(1)) >= jump_seconds
        assert float(gaps.group(2)) < _JUMP_LEASE_SECONDS

        agent.release_operation.set()
        assert await asyncio.wait_for(turn, timeout=10) == "sleeping-turn"
        await _wait_for(lambda: not registry._active)
        assert registry._lease_lost is False, registry.owner_fence_reason
    finally:
        await _close_sleeping_owner(registry, agent, turn, db)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_clock_discontinuity_after_a_reap_fences_as_removed(
    tmp_path, monkeypatch, caplog
):
    """T2: the same jump, but a peer reaped the row first: it is ABSENT."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    caplog.set_level(logging.WARNING, logger="kestrel_sovereign.stop.invocation")
    db, _store, registry, agent, gate, turn, generation_id = await _sleeping_owner(
        tmp_path, monkeypatch, lease_seconds=_JUMP_LEASE_SECONDS
    )
    peer_db = await AsyncDatabase.sqlite(str(tmp_path / "clock-jump.db"))
    peer = DistributedInvocationStore(peer_db)
    try:
        await gate.close()
        await _jump_database_clock(monkeypatch, db, 5.0)
        assert await peer.reap_expired(
            (generation_id,), lease_seconds=_JUMP_LEASE_SECONDS
        ) == (generation_id,)
        gate.open()

        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(turn, timeout=10)
        reason = registry._fence_reason
        assert reason.startswith(
            "durable generation was lost: the owner heartbeat's renewal found "
            "it removed; "
        ), reason
        assert re.search(_GAPS + ": clock discontinuity$", reason), reason
        assert _revival_warnings(caplog) == []
    finally:
        await _close_sleeping_owner(registry, agent, turn, db, peer_db)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_clock_discontinuity_never_revives_a_row_a_stop_marked(
    tmp_path, monkeypatch, caplog
):
    """T3: the same jump with ``stop_requested = 1``: no revive, Stop honoured."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    caplog.set_level(logging.WARNING, logger="kestrel_sovereign.stop.invocation")
    db, _store, registry, agent, gate, turn, generation_id = await _sleeping_owner(
        tmp_path, monkeypatch, lease_seconds=_JUMP_LEASE_SECONDS
    )
    peer_db = await AsyncDatabase.sqlite(str(tmp_path / "clock-jump.db"))
    peer = DistributedInvocationRegistry(
        DistributedInvocationStore(peer_db), poll_seconds=0.02
    )
    try:
        await gate.close()
        await _jump_database_clock(monkeypatch, db, 5.0)
        ticket = await peer.request_turn(agent.agent_id, "sleeping-turn")
        assert ticket.generation_ids == (generation_id,)
        gate.open()

        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(turn, timeout=10)
        assert registry._fence_reason.startswith(
            "durable generation was lost: the owner heartbeat's renewal found "
            "it expired and did not revive it: a Stop was requested for it; "
        ), registry._fence_reason
        assert _revival_warnings(caplog) == []
        assert (
            await peer.wait_for_stop(ticket, timeout_seconds=10)
            is StopDisposition.STOPPED
        )
    finally:
        await peer.close()
        await _close_sleeping_owner(registry, agent, turn, db, peer_db)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_genuine_stall_fences_with_the_lapse_never_as_lost(
    tmp_path, monkeypatch
):
    """T4: both clocks advance past the lease: the owner's own lease lapsed.

    The heartbeat and the registry's loop both stall, so the first thing the
    registry observes is a renewal that found the row expired. The renewal
    does not revive it, because the owner's monotonic lease had lapsed, and
    the registry reports the lapse, never "durable generation was lost".
    """

    db, _store, registry, agent, gate, turn, generation_id = await _sleeping_owner(
        tmp_path, monkeypatch, lease_seconds=_HEALTHY_LEASE_SECONDS
    )
    try:
        await gate.close()
        opener = threading.Timer(_PAST_HEALTHY_LEASE_SECONDS, gate.open)
        opener.start()
        # Blocks the registry's loop until a renewal has run past the lease.
        assert gate.finished.wait(timeout=30)
        kept = registry._heartbeat.latest_renewed().poll.expired_generation(
            generation_id
        )
        registry._observe_owner_heartbeat()

        assert kept is not None and kept.kept.startswith(
            "the owner's monotonic lease had lapsed"
        ), kept
        assert registry._lease_lost is True
        reason = registry._fence_reason
        assert reason.startswith("owner lease not renewed for "), reason
        assert "durable generation was lost" not in reason
        assert re.search(_GAPS, reason), reason
        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(turn, timeout=10)
    finally:
        await _close_sleeping_owner(registry, agent, turn, db)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.parametrize("jump_seconds", [0.0, 5.0])
async def test_every_fence_reason_names_both_clock_gaps(
    tmp_path, monkeypatch, jump_seconds
):
    """T6: a fence names the wall and monotonic gaps, and a discontinuity."""

    db, _store, registry, agent, gate, turn, generation_id = await _sleeping_owner(
        tmp_path, monkeypatch, lease_seconds=_JUMP_LEASE_SECONDS
    )
    try:
        await gate.close()
        if jump_seconds:
            await _jump_database_clock(monkeypatch, db, jump_seconds)
        await db.execute_commit(
            "DELETE FROM stop_active_invocations WHERE generation_id = ?",
            (generation_id,),
        )
        gate.open()

        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(turn, timeout=10)
        reason = registry._fence_reason
        gaps = re.search(_GAPS + "(: clock discontinuity)?$", reason)
        assert gaps is not None, reason
        assert float(gaps.group(1)) >= jump_seconds
        assert float(gaps.group(2)) < _JUMP_LEASE_SECONDS
        assert (gaps.group(3) is not None) is bool(jump_seconds), reason
        assert reason in registry.owner_fence_reason
    finally:
        await _close_sleeping_owner(registry, agent, turn, db)


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_renewal_sorts_rows_and_revives_only_what_may_be(db_backend):
    """Each row is LIVE, EXPIRED or ABSENT; only an eligible EXPIRED row revives.

    An expired row is kept expired when a Stop marked it, when it already has
    an unresolved record, or when the owner's monotonic lease does not vouch
    for it: none offered, or one that lapsed.
    """

    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.stop.invocation import _RevivalBasis

    store = DistributedInvocationStore(AsyncDatabase(db_backend))
    await store.ensure_schema()
    suffix = uuid4().hex
    owner_id = f"owner-{suffix}"
    agent_id = f"did:test:sorted-{suffix}"
    names = ("live", "revivable", "stopped", "unresolved")
    generations = {name: f"{name}-{suffix}" for name in names}
    for index, name in enumerate(names, start=1):
        assert await store.register(
            generation_id=generations[name],
            agent_id=agent_id,
            turn_id=f"{name}-turn-{suffix}",
            owner_id=owner_id,
            request_generation=index,
        )
    stale = "2000-01-01T00:00:00.000+00:00"
    for name in ("revivable", "stopped", "unresolved"):
        await store._db.execute(
            "UPDATE stop_active_invocations SET heartbeat_at = ? "
            "WHERE generation_id = ?",
            (stale, generations[name]),
        )
    await store._db.execute(
        "UPDATE stop_active_invocations SET stop_requested = 1 "
        "WHERE generation_id = ?",
        (generations["stopped"],),
    )
    await store._db.execute(
        "INSERT INTO stop_unresolved_invocations (generation_id, agent_id, "
        "turn_digest, request_generation, owner_id, expired_at) "
        "VALUES (?, ?, 'sha256:unresolved', 4, ?, ?)",
        (generations["unresolved"], agent_id, owner_id, stale),
    )
    lease = _JUMP_LEASE_SECONDS

    def kept(poll):
        return {row.generation_id: row.kept for row in poll.expired}

    unvouched = await store.poll_owner(owner_id, lease_seconds=lease)
    assert unvouched.live_generation_ids == (generations["live"],)
    assert set(kept(unvouched).values()) == {
        "a Stop was requested for it",
        "it already has an unresolved record",
        "no monotonic lease of its owner vouched for it",
    }
    assert unvouched.clock is not None

    lapsed = _RevivalBasis()
    lapsed.publish(owner_id, time.monotonic() - 3 * lease)
    poll = await store.poll_owner(owner_id, lease_seconds=lease, revival=lapsed)
    assert kept(poll)[generations["revivable"]].startswith(
        "the owner's monotonic lease had lapsed"
    )
    assert poll.revived_generation_ids == ()

    another_owner = _RevivalBasis()
    another_owner.publish(f"other-{suffix}", time.monotonic())
    poll = await store.poll_owner(
        owner_id, lease_seconds=lease, revival=another_owner
    )
    assert kept(poll)[generations["revivable"]] == (
        "no monotonic lease of its owner vouched for it"
    )

    healthy = _RevivalBasis()
    healthy.publish(owner_id, time.monotonic())
    poll = await store.poll_owner(owner_id, lease_seconds=lease, revival=healthy)
    assert poll.revived_generation_ids == (generations["revivable"],)
    assert set(poll.live_generation_ids) == {
        generations["live"], generations["revivable"]
    }
    assert kept(poll) == {
        generations["stopped"]: "a Stop was requested for it",
        generations["unresolved"]: "it already has an unresolved record",
    }
    assert poll.stop_generation_ids == (generations["stopped"],)
    rows = dict(
        await store._db.fetchall(
            "SELECT generation_id, heartbeat_at FROM stop_active_invocations "
            "WHERE owner_id = ?",
            (owner_id,),
        )
    )
    assert rows[generations["revivable"]] != stale
    assert rows[generations["stopped"]] == stale
    assert rows[generations["unresolved"]] == stale

    # ABSENT: a removed row is in neither list.
    await store._db.execute(
        "DELETE FROM stop_active_invocations WHERE generation_id = ?",
        (generations["live"],),
    )
    poll = await store.read_owner(owner_id, lease_seconds=lease)
    assert generations["live"] not in poll.live_generation_ids
    assert poll.expired_generation(generations["live"]) is None


class _HeartbeatMovesBeforeRevival:
    """A Stop database whose expired row's heartbeat changes before its CAS.

    No other connection can change the row inside the renewal's lock, so the
    compare-and-swap is reached through the renewal's own connection: the
    heartbeat is moved just before the revival ``UPDATE`` runs.
    """

    def __init__(self, db, generation_id: str):
        self._db = db
        self._generation_id = generation_id

    def __getattr__(self, name):
        return getattr(self._db, name)

    async def execute(self, query, params=()):
        if query.startswith(
            "UPDATE stop_active_invocations SET heartbeat_at"
        ) and "AND heartbeat_at = ?" in query:
            await self._db.execute(
                "UPDATE stop_active_invocations SET heartbeat_at = ? "
                "WHERE generation_id = ?",
                ("2000-01-01T00:00:01.000+00:00", self._generation_id),
            )
        return await self._db.execute(query, params)


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_revival_counts_only_when_its_compare_and_swap_changes_one_row(
    db_backend,
):
    """The revival is a CAS on the heartbeat the renewal read; a changed one keeps the row expired."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.stop.invocation import _RevivalBasis

    db = AsyncDatabase(db_backend)
    await DistributedInvocationStore(db).ensure_schema()
    suffix = uuid4().hex
    owner_id = f"owner-{suffix}"
    generation_id = f"moved-{suffix}"
    store = DistributedInvocationStore(_HeartbeatMovesBeforeRevival(db, generation_id))
    assert await store.register(
        generation_id=generation_id,
        agent_id=f"did:test:moved-{suffix}",
        turn_id=f"moved-turn-{suffix}",
        owner_id=owner_id,
        request_generation=1,
    )
    await db.execute(
        "UPDATE stop_active_invocations SET heartbeat_at = ? WHERE generation_id = ?",
        ("2000-01-01T00:00:00.000+00:00", generation_id),
    )
    healthy = _RevivalBasis()
    healthy.publish(owner_id, time.monotonic())

    poll = await store.poll_owner(
        owner_id, lease_seconds=_JUMP_LEASE_SECONDS, revival=healthy
    )

    assert poll.revived_generation_ids == ()
    assert poll.expired_generation(generation_id).kept == (
        "its heartbeat changed before it could be revived"
    )


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_reaper_that_read_the_row_before_its_revival_changes_nothing(
    db_backend,
):
    """T5: after a revival, a reaper's retirement conditioned on the heartbeat it read moves nothing."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.stop.invocation import _RevivalBasis

    store = DistributedInvocationStore(AsyncDatabase(db_backend))
    await store.ensure_schema()
    suffix = uuid4().hex
    owner_id = f"owner-{suffix}"
    generation_id = f"revived-{suffix}"
    assert await store.register(
        generation_id=generation_id,
        agent_id=f"did:test:revived-{suffix}",
        turn_id=f"revived-turn-{suffix}",
        owner_id=owner_id,
        request_generation=1,
    )
    stale = "2000-01-01T00:00:00.000+00:00"
    await store._db.execute(
        "UPDATE stop_active_invocations SET heartbeat_at = ? WHERE generation_id = ?",
        (stale, generation_id),
    )
    healthy = _RevivalBasis()
    healthy.publish(owner_id, time.monotonic())
    poll = await store.poll_owner(
        owner_id, lease_seconds=_JUMP_LEASE_SECONDS, revival=healthy
    )
    assert poll.revived_generation_ids == (generation_id,)

    async with store._db.transaction(immediate=True):
        retired = await store._retire_expired_generation(
            generation_id, stale, lease_seconds=_JUMP_LEASE_SECONDS
        )

    assert retired is False
    row = await store._db.fetchone(
        "SELECT heartbeat_at FROM stop_active_invocations WHERE generation_id = ?",
        (generation_id,),
    )
    assert row is not None and row[0] != stale
    assert await store._db.fetchone(
        "SELECT 1 FROM stop_unresolved_invocations WHERE generation_id = ?",
        (generation_id,),
    ) is None
    assert await store.reap_expired(
        (generation_id,), lease_seconds=_JUMP_LEASE_SECONDS
    ) == ()


class _ReaperPausedAfterInsert:
    """A Stop database whose reaper waits between its INSERT and its DELETE."""

    def __init__(self, db):
        self._db = db
        self.inserted = asyncio.Event()
        self.release = asyncio.Event()

    def __getattr__(self, name):
        return getattr(self._db, name)

    async def execute(self, query, params=()):
        result = await self._db.execute(query, params)
        if query.startswith("INSERT INTO stop_unresolved_invocations"):
            self.inserted.set()
            await self.release.wait()
        return result


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.timeout(60)
async def test_a_reaper_holds_the_row_so_a_revival_cannot_split_its_retirement(
    db_backend,
):
    """On PostgreSQL the reaper locks the row before it retires it.

    Without the lock a revival could commit between the reaper's INSERT and
    its DELETE: the DELETE would then find a changed heartbeat and fail the
    reaper's transaction, so a waiting Stop would raise instead of answering.
    With it, the revival waits for the reaper and then finds the row removed.
    """

    if db_backend.backend_type != "postgres":
        pytest.skip("a SQLite reaper already holds the writer slot")
    import asyncpg
    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.stop.invocation import _RevivalBasis
    from kestrel_sovereign.stop.owner_heartbeat import independent_database_opener

    db = AsyncDatabase(db_backend)
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    suffix = uuid4().hex
    owner_id = f"owner-{suffix}"
    generation_id = f"split-{suffix}"
    assert await store.register(
        generation_id=generation_id,
        agent_id=f"did:test:split-{suffix}",
        turn_id=f"split-turn-{suffix}",
        owner_id=owner_id,
        request_generation=1,
    )
    await db.execute(
        "UPDATE stop_active_invocations SET heartbeat_at = ? WHERE generation_id = ?",
        ("2000-01-01T00:00:00.000+00:00", generation_id),
    )
    paused = _ReaperPausedAfterInsert(db)
    reaper = asyncio.create_task(
        DistributedInvocationStore(paused).reap_expired(
            (generation_id,), lease_seconds=_JUMP_LEASE_SECONDS
        )
    )
    healthy = _RevivalBasis()
    healthy.publish(owner_id, time.monotonic())
    args, kwargs = db_backend.independent_connection_recipe()
    watcher = await asyncpg.connect(*args, **kwargs)
    renewal = None
    try:
        await asyncio.wait_for(paused.inserted.wait(), timeout=10)
        async with independent_database_opener(db)() as renewing_db:
            renewal = asyncio.create_task(
                DistributedInvocationStore(renewing_db).poll_owner(
                    owner_id, lease_seconds=_JUMP_LEASE_SECONDS, revival=healthy
                )
            )
            for _ in range(500):
                if renewal.done():
                    break
                waiting = await watcher.fetchval(
                    "SELECT count(*) FROM pg_stat_activity "
                    "WHERE datname = current_database() "
                    "AND wait_event_type = 'Lock' "
                    "AND query LIKE '%stop_active_invocations%'"
                )
                if waiting:
                    break
                await asyncio.sleep(0.01)
            paused.release.set()
            assert await asyncio.wait_for(reaper, timeout=10) == (generation_id,)
            poll = await asyncio.wait_for(renewal, timeout=10)
        assert poll.revived_generation_ids == ()
        assert generation_id not in poll.live_generation_ids
        assert poll.expired_generation(generation_id) is None
    finally:
        paused.release.set()
        await asyncio.gather(reaper, return_exceptions=True)
        if renewal is not None:
            await asyncio.gather(renewal, return_exceptions=True)
        await watcher.close()


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_confirm_read_leaves_an_expired_row_to_the_heartbeat(
    tmp_path, monkeypatch, caplog
):
    """A turn binding that reads its row past the cutoff does not fence (#4081).

    The read renews nothing, so it cannot revive the row. While the owner's
    monotonic lease holds it leaves the row to the heartbeat, whose next
    renewal revives it; only a removed row fences here.
    """

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    caplog.set_level(logging.WARNING, logger="kestrel_sovereign.stop.invocation")
    db = await AsyncDatabase.sqlite(str(tmp_path / "confirm-expired.db"))
    store = DistributedInvocationStore(db)
    await store.ensure_schema()
    registry = DistributedInvocationRegistry(
        store, poll_seconds=0.02, owner_lease_seconds=_JUMP_LEASE_SECONDS
    )
    agent = _ReplicaAgent("did:test:confirm-expired")
    gate = _RenewalGate(monkeypatch)
    try:
        assert await registry.register(agent, "private-request", 1)
        registry.start()
        await _wait_for(lambda: registry._clock_gaps is not None)
        await gate.close()
        await _jump_database_clock(monkeypatch, db, 5.0)

        assert await registry.bind_public_turn(
            agent, "public-turn", "private-request", 1
        )
        assert registry._lease_lost is False, registry.owner_fence_reason

        gate.open()
        await _wait_for(lambda: bool(_revival_warnings(caplog)))
        await asyncio.sleep(0.2)
        assert registry._lease_lost is False, registry.owner_fence_reason
    finally:
        gate.open()
        await registry.close()
        await db.close()


class _InventoryReadAfterAPause:
    """A Stop database whose renewal pauses between its writes and its inventory.

    The renewal reads the owner's rows twice: once, locked, to renew them, and
    again after its writes. The second read waits ``pause`` seconds first, as
    a host that sleeps between the two statements would.
    """

    def __init__(self, db, pause: float):
        self._db = db
        self._pause = pause
        self._reads = 0

    def __getattr__(self, name):
        return getattr(self._db, name)

    async def fetchall(self, query, params=()):
        if query.startswith("SELECT generation_id, heartbeat_at, stop_requested"):
            self._reads += 1
            if self._reads == 2:
                await asyncio.sleep(self._pause)
        return await self._db.fetchall(query, params)


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_pause_inside_the_renewal_does_not_expire_what_it_renewed(
    db_backend,
):
    """The inventory is judged at the renewal's one clock reading (#4081).

    Judged by a later statement clock instead, a row the renewal had just
    renewed read as expired after a pause longer than the lease, and the
    registry fenced on a row it had renewed.
    """

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = AsyncDatabase(db_backend)
    await DistributedInvocationStore(db).ensure_schema()
    suffix = uuid4().hex
    owner_id = f"owner-{suffix}"
    generation_id = f"paused-{suffix}"
    store = DistributedInvocationStore(
        _InventoryReadAfterAPause(db, _PAST_HEALTHY_LEASE_SECONDS)
    )
    assert await store.register(
        generation_id=generation_id,
        agent_id=f"did:test:paused-{suffix}",
        turn_id=f"paused-turn-{suffix}",
        owner_id=owner_id,
        request_generation=1,
    )

    poll = await store.poll_owner(owner_id, lease_seconds=_HEALTHY_LEASE_SECONDS)

    assert poll.live_generation_ids == (generation_id,)
    assert poll.expired == ()
