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
from kestrel_sovereign.stop.invocation import open_distributed_invocation_store
from kestrel_sovereign.stop.owner_heartbeat import (
    LEASE_ENDED,
    OwnerHeartbeat,
    OwnerLeaseOver,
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


class _ManualClock:
    """A Stop owner lease clock that moves only when the test advances it (#4340).

    Pass it as ``clock=`` to a ``DistributedInvocationRegistry``. The registry
    reads every lease age by it and passes it to its heartbeat and to every
    renewal's clock reading, so a real database round trip, however slow,
    adds no lease age: a renewal whose commit takes a lease still began and
    finished at the instant the test last set. The heartbeat reads it on its
    own thread, so every read and advance holds one lock.

    It starts far from ``time.monotonic()``, so an instant read from the
    real clock compared with one read from this one gives an age of about a
    billion seconds, never a plausible lease age. The event loop's own time
    stays real, and so does every sleep and ``wait_for``.

    Two registry waits end by this clock, not the loop's, so a clock that
    stands still never ends them. A test that reaches either must advance
    the clock, or it waits until pytest's timeout:

    - an admission waiting for a heartbeat thread that has not renewed the
      owner (``_require_renewing_heartbeat``), refused one lease after the
      thread's start (``_newest_restart_failure``);
    - the re-establishment of ownership after a fence
      (``_reacquire_owner_lease``), given up one lease after it began.

    A clock that stands still also makes instants equal, and equal instants
    lose the "began after" order two checks rely on. A generation counts as
    lost only when a renewal that did not find it began strictly after its
    admission (``admitted_at < renewal.started``), so while the clock stands
    still a lost generation is not detected. A renewal counts as the newest
    thread's when it began at or after that thread's launch
    (``renewed_since_launch``), so a renewal by an earlier thread at the same
    instant counts as the newest thread's. A test that relies on either order
    advances the clock between the two instants.
    """

    START = 1_000_000_000.0

    def __init__(self, start: float = START):
        self._lock = threading.Lock()
        self._now = float(start)

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> float:
        """Move the clock ``seconds`` forward; return the new instant."""

        if seconds < 0:
            raise ValueError("a monotonic clock never moves back")
        with self._lock:
            self._now += seconds
            return self._now

    def move_to(self, instant: float) -> float:
        """Move the clock to exactly ``instant``, never back; return it."""

        with self._lock:
            if instant < self._now:
                raise ValueError("a monotonic clock never moves back")
            self._now = float(instant)
            return self._now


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


class _HeartbeatThreadGate:
    """Hold work on the owner heartbeat's thread until the test opens the gate.

    The work calls :meth:`wait_if_held` on the heartbeat thread. While the
    gate is held, that sets ``parked`` and waits, so the work goes no further
    until the test calls :meth:`open`.

    Work still waiting ``timeout`` seconds after it parked is recorded as late
    and goes on waiting. Nothing is asserted on the heartbeat thread: an
    assertion there kills the thread, or fails the renewal it was in, and the
    test then fails later with a less useful message. :meth:`open`, on the
    test's own task, fails the test by name instead (#4302, #4312). A test
    calls :meth:`release` in its ``finally``, so held work is never left
    waiting.

    ``name`` names the gate, and ``held`` the work it holds, in that failure.
    """

    def __init__(self, name: str, held: str, *, timeout: float = 10.0):
        self._name = name
        self._held = held
        self._timeout = timeout
        self._lock = threading.Lock()
        self._open = threading.Event()
        self._open.set()
        self._timed_out = False
        self.parked = threading.Event()

    @property
    def timed_out(self) -> bool:
        """Whether held work has waited past ``timeout``."""

        with self._lock:
            return self._timed_out

    def hold(self) -> None:
        """Make the next work to reach the gate wait there until :meth:`open`."""

        self.parked.clear()
        self._open.clear()

    def wait_if_held(self) -> bool:
        """On the heartbeat thread: wait here while the gate is held.

        Returns whether the gate was held when the work reached it.
        """

        if self._open.is_set():
            return False
        self.parked.set()
        if not self._open.wait(self._timeout):
            with self._lock:
                if not self._open.is_set():
                    self._timed_out = True
            self._open.wait()
        return True

    def open(self) -> None:
        """Let held work through; fail if it waited past ``timeout``."""

        with self._lock:
            self._open.set()
            timed_out = self._timed_out
        if timed_out:
            raise AssertionError(
                f"the {self._name} timed out: {self._held} waited more than "
                f"{self._timeout:g} s at it before the test opened it"
            )

    def release(self) -> None:
        """Let any held work through without judging it, for cleanup."""

        self._open.set()


class _RenewalGate(_HeartbeatThreadGate):
    """Park the owner heartbeat's renewals before they begin, then release them.

    Every renewal passes through :func:`_patch_heartbeat_renewal`. While the
    gate is closed a renewal waits at entry, before its lease statement, so
    the owner's lease ages as if its heartbeat had stopped. Admission waits
    for the identity's first accepted renewal (#4280, L1a), so a test closes
    the gate only after it has admitted. ``finished`` is set by the first
    renewal to finish after the gate opens. A renewal held past ``timeout``
    fails the test at :meth:`open`, never on the heartbeat thread (#4312).
    """

    def __init__(self, monkeypatch, *, timeout: float = 10.0):
        super().__init__("renewal gate", "the heartbeat's renewal", timeout=timeout)
        self.finished = threading.Event()
        _patch_heartbeat_renewal(monkeypatch, self._renew)

    async def _renew(self, original, store, owner_id, **kwargs):
        released = self.wait_if_held()
        result = await original(store, owner_id, **kwargs)
        if released:
            self.finished.set()
        return result

    async def close(self) -> None:
        """Close the gate and wait until a renewal is parked at it."""

        self.finished.clear()
        self.hold()
        assert await asyncio.to_thread(self.parked.wait, 10), (
            "no renewal reached the renewal gate within 10 s of its closing"
        )


class _PublishOverGate(_HeartbeatThreadGate):
    """Hold the owner heartbeat's lease-over publication until the test opens it.

    Every ``OwnerHeartbeat._publish_over`` passes through the gate, on the
    heartbeat thread. While the gate is held, a publication sets ``parked``
    and waits, so nothing learns that the identity's lease is over until the
    test calls :meth:`open`. A publication held past ``timeout`` fails the
    test at :meth:`open`, never on the heartbeat thread (#4302).
    """

    def __init__(self, monkeypatch, *, timeout: float = 10.0):
        super().__init__(
            "publish gate",
            "the heartbeat's lease-over publication",
            timeout=timeout,
        )
        publish_over = OwnerHeartbeat._publish_over

        def gated(heartbeat, owner_id, started, over):
            self.wait_if_held()
            return publish_over(heartbeat, owner_id, started, over)

        monkeypatch.setattr(OwnerHeartbeat, "_publish_over", gated)


async def _open_sqlite_stop_store(path):
    """A SQLite Stop database at ``path`` and its store, schema created.

    A failure part-way closes what was opened, the store's lease file
    included (#4280), rather than leaking it to the interpreter.
    """

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(path))
    try:
        store = await open_distributed_invocation_store(db)
    except BaseException:
        await db.close()
        raise
    try:
        await store.ensure_schema()
    except BaseException:
        try:
            await store.close_lease_database()
        finally:
            await db.close()
        raise
    return db, store


def _record_fences(registry) -> None:
    """Keep ``(time.monotonic(), reason)`` of every fence on ``registry.fences``.

    The relay may re-establish ownership, which clears ``_lease_lost`` and
    ``_fence_reason``, before a test reads them; a fence recorded here stays.
    """

    fences: list[tuple[float, str]] = []
    fail_closed = registry._fail_closed_owner

    def recording(*args, **kwargs):
        was_lost = registry._lease_lost
        fail_closed(*args, **kwargs)
        if registry._lease_lost and not was_lost:
            fences.append((time.monotonic(), registry._fence_reason))

    registry._fail_closed_owner = recording
    registry.fences = fences


async def _stop_relay(registry) -> None:
    """Cancel the registry's relay, so only the call under test observes.

    The heartbeat keeps renewing on its own thread; nothing on the loop folds
    its renewals in, judges the lease or re-establishes ownership except the
    registry's own entry points.
    """

    relay = registry._relay_task
    relay.cancel()
    await asyncio.gather(relay, return_exceptions=True)
    registry._relay_task = None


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

    db, store = await _open_sqlite_stop_store(tmp_path / "self-fence-provenance.db")
    registry = DistributedInvocationRegistry(store)
    registry.start()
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

    store = await open_distributed_invocation_store(AsyncDatabase(db_backend))
    try:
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
    finally:
        await store.close_lease_database()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_public_turn_uuid_binding_has_sqlite_postgres_parity(db_backend):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    store = await open_distributed_invocation_store(AsyncDatabase(db_backend))
    try:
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
    finally:
        await store.close_lease_database()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_owner_lease_expiry_has_sqlite_postgres_parity(db_backend):
    """A lease a lease old is declared ended and its generation retired, and
    the ended identity's next renewal finds it ended (#4280)."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    store = await open_distributed_invocation_store(AsyncDatabase(db_backend))
    try:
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
        await store.lease.insert_if_absent(owner_id)
        stale = "2000-01-01T00:00:00.000+00:00"
        await store.lease_db.execute(
            "UPDATE stop_owner_leases SET renewed_at = ? WHERE owner_id = ?",
            (stale, owner_id),
        )

        reaped = await store.reap_expired((generation_id,), lease_seconds=0.03)
        poll = await store.poll_owner(owner_id, insert=False)

        assert reaped == (generation_id,)
        lease = await store.lease.read(owner_id)
        assert lease.ended and lease.renewed_at == stale
        assert isinstance(poll, OwnerLeaseOver) and poll.outcome == LEASE_ENDED
        assert len(await store.remaining((generation_id,))) == 1
        await store.complete(generation_id, owner_id)
        assert await store.remaining((generation_id,)) == ()
    finally:
        await store.close_lease_database()


async def _shared_registries(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    path = tmp_path / "distributed-stop.db"
    first_db, first_store = await _open_sqlite_stop_store(path)
    try:
        second_db = await AsyncDatabase.sqlite(str(path))
    except BaseException:
        await first_store.close_lease_database()
        await first_db.close()
        raise
    try:
        second_store = await open_distributed_invocation_store(second_db)
    except BaseException:
        await first_store.close_lease_database()
        await first_db.close()
        await second_db.close()
        raise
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
    first_db, store = await _open_sqlite_stop_store(path)
    second_db = waiter_store = None
    generation_id = "crashed-generation"
    try:
        second_db = await AsyncDatabase.sqlite(str(path))
        waiter_store = await open_distributed_invocation_store(second_db)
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
        try:
            await store.close_lease_database()
            if waiter_store is not None:
                await waiter_store.close_lease_database()
        finally:
            await first_db.close()
            if second_db is not None:
                await second_db.close()


@pytest.mark.asyncio
async def test_an_ended_owner_lease_is_never_renewed_again(tmp_path):
    """``ended_at`` is never cleared: not by a renewal, nor by an insert."""

    db, store = await _open_sqlite_stop_store(tmp_path / "non-revivable-owner.db")
    try:
        await store.lease.insert_if_absent("ended-owner")
        stale = "2000-01-01T00:00:00.000+00:00"
        await store.lease_db.execute(
            "UPDATE stop_owner_leases SET renewed_at = ? WHERE owner_id = ?",
            (stale, "ended-owner"),
        )
        assert await store.lease.declare_ended(
            "ended-owner", stale, lease_seconds=0.03
        ) == 1

        poll = await store.poll_owner("ended-owner", insert=True)

        assert isinstance(poll, OwnerLeaseOver) and poll.outcome == LEASE_ENDED
        lease = await store.lease.read("ended-owner")
        assert lease.ended and lease.renewed_at == stale
    finally:
        await store.close_lease_database()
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


def _spin_until(predicate, *, cause, timeout: float = 10.0) -> None:
    """Wait for ``predicate()`` while keeping the event loop blocked.

    For a test that stalls the loop on purpose: it never yields, so nothing
    on the loop runs meanwhile. On timeout it fails with ``cause()``.
    """

    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(cause())
        time.sleep(0.002)


async def _wait_for(predicate, *, timeout: float = 10.0, cause=None) -> None:
    """Wait until ``predicate()`` holds, for at most ``timeout`` seconds.

    On timeout the failure says why when ``cause`` is given: it is called
    then, and its text is the message.
    """

    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(
                "condition was not reached" if cause is None else cause()
            )
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_missed_renewal_fences_in_flight_then_admits_under_new_epoch(
    tmp_path, monkeypatch
):
    """One missed renewal must not fence every later turn (#3337)."""

    db, store = await _open_sqlite_stop_store(tmp_path / "owner-reacquisition.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    registry.start()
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
            await store.read_owner(fenced_owner_id)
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

    db, store = await _open_sqlite_stop_store(tmp_path / "failed-reacquisition.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
    )
    registry.start()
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

    db, store = await _open_sqlite_stop_store(tmp_path / "stale-relay-owner.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    registry.start()
    agent = _ReplicaAgent("did:test:stale-relay-owner")
    fenced_owner_id = registry._owner_id
    armed = threading.Event()
    stale_poll_entered = threading.Event()
    release_stale_poll = threading.Event()

    async def pause_fenced_owner_poll(original, store, owner_id, **kwargs):
        if owner_id == fenced_owner_id and armed.is_set():
            stale_poll_entered.set()
            # Holds the heartbeat thread, as a hung database call would; a
            # bounded wait, so a failure before the release cannot hang it.
            assert release_stale_poll.wait(timeout=10)
            # Every row the fenced owner held reads as lost.
            return type(await original(store, owner_id, **kwargs))((), ())
        return await original(store, owner_id, **kwargs)

    _patch_heartbeat_renewal(monkeypatch, pause_fenced_owner_poll)
    reacquisition = None
    try:
        assert await registry.register(agent, "fenced-turn", 1)
        armed.set()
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

    db, store = await _open_sqlite_stop_store(tmp_path / "fenced-readmission.db")
    # This exercises explicit epoch fencing, not wall-clock expiry. Keep the
    # production owner lease so healthy SQLite admission reaches the actual
    # stale-generation assertions; the short poll cadence is test-only.
    registry = DistributedInvocationRegistry(store, poll_seconds=0.01)
    registry.start()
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

    db, store = await _open_sqlite_stop_store(tmp_path / "independent-abandon.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
    )
    registry.start()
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
    monkeypatch.setattr(invocation_module, "_DEFAULT_CLOSE_DRAIN_SECONDS", 0.5)
    db, store = await _open_sqlite_stop_store(tmp_path / "hung-abandon.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
    )
    registry.start()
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
    db, store = await _open_sqlite_stop_store(tmp_path / "idle-owner-lease.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    registry.start()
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
async def test_single_row_admission_does_not_refresh_owner_wide_lease(
    tmp_path, monkeypatch
):
    """A new row cannot renew older rows that register did not heartbeat.

    The insert renews nothing (#4280, M5): every generation's lease runs from
    the start of the owner's newest accepted renewal. A newer admission half
    a lease after that renewal leaves the older row's lease where it was, so
    the owner fences a lease after the renewal, not after the admission. The
    older row's basis is checked directly: an admission that refreshed only
    the other rows, and followed M5 for its own, would still be refused at
    the third admission, through the newer row.
    """

    lease = 2 * _HEALTHY_LEASE_SECONDS
    db, store = await _open_sqlite_stop_store(tmp_path / "owner-wide-lease.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=lease,
    )
    registry.start()
    agent = _ReplicaAgent("did:test:owner-wide-lease")
    gate = _RenewalGate(monkeypatch)
    try:
        assert await registry.register(agent, "older-turn", 1)
        # Nothing renews from here on; only admissions touch the rows.
        await gate.close()
        last = registry._heartbeat.latest_accepted(registry._owner_id)

        older_generation_id = registry._by_local_generation[
            (id(agent), "older-turn", 1)
        ]

        await asyncio.sleep(max(0.0, last.started + lease / 2 - time.monotonic()))
        assert await registry.register(agent, "newer-turn", 2)
        newer_admitted_at = time.monotonic()
        newer_generation_id = registry._by_local_generation[
            (id(agent), "newer-turn", 2)
        ]
        # No accepted renewal began after ``last``: neither row's lease can
        # run from later than its start, the older row's above all.
        assert registry._renewed_at[older_generation_id] <= last.started
        assert registry._renewed_at[newer_generation_id] <= last.started
        await asyncio.sleep(max(0.0, last.started + lease + 0.1 - time.monotonic()))
        # Past the lease from the renewal, still inside one from the admission.
        assert time.monotonic() - newer_admitted_at < lease

        with pytest.raises(InvocationSelfFencedError):
            await registry.register(agent, "third-turn", 3)
        assert registry._lease_lost is True
    finally:
        gate.release()
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_registration_that_outlasts_existing_owner_lease_self_fences(
    tmp_path, monkeypatch
):
    """A slow insert cannot revive an owner whose prior lease expired.

    The admission's own observation after its insert fences the owner (M5):
    the relay is stopped, so nothing else observes the lapse first.
    """

    db, store = await _open_sqlite_stop_store(tmp_path / "admission-lease-race.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    _record_fences(registry)
    registry.start()
    agent = _ReplicaAgent("did:test:admission-lease-race")
    original_register = store.register
    inserted = asyncio.Event()
    release_insert = asyncio.Event()
    gate = _RenewalGate(monkeypatch)
    admission = None

    try:
        assert await registry.register(agent, "older-turn", 1)
        older_generation_id = registry._by_local_generation[
            (id(agent), "older-turn", 1)
        ]
        await _stop_relay(registry)
        # The heartbeat stops renewing: the owner's lease ages from here.
        await gate.close()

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
        # Past the lease while the insert's reply is delayed: nothing fenced.
        assert registry.fences == [] and registry._lease_lost is False
        released_at = time.monotonic()
        release_insert.set()

        with pytest.raises(InvocationSelfFencedError) as refused:
            await admission
        assert str(refused.value) == (
            "distributed Stop owner lease was lost during admission"
        )
        # The admission's observation after its insert fenced the owner.
        assert len(registry.fences) == 1
        fenced_at, reason = registry.fences[0]
        assert fenced_at >= released_at
        assert reason.startswith("owner lease not renewed for "), reason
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
        gate.release()
        if admission is not None:
            await asyncio.gather(admission, return_exceptions=True)
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_first_registration_rejects_row_reaped_during_delayed_reply(
    tmp_path, monkeypatch
):
    """An idle owner cannot derive a fresh lease from a late SQL reply.

    Its heartbeat stops while the insert's reply is delayed, so a peer's Stop
    declares its lease ended and retires the row (#4280). The admission that
    finally returns must not run cognition.
    """

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    path = tmp_path / "first-admission-lease-race.db"
    owner_db, owner_store = await _open_sqlite_stop_store(path)
    try:
        peer_db = await AsyncDatabase.sqlite(str(path))
    except BaseException:
        await owner_store.close_lease_database()
        await owner_db.close()
        raise
    try:
        peer_store = await open_distributed_invocation_store(peer_db)
    except BaseException:
        await owner_store.close_lease_database()
        await owner_db.close()
        await peer_db.close()
        raise
    registry = DistributedInvocationRegistry(
        owner_store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    registry.start()
    agent = _ReplicaAgent("did:test:first-admission-lease-race")
    original_register = owner_store.register
    inserted = asyncio.Event()
    release_reply = asyncio.Event()
    gate = _RenewalGate(monkeypatch)

    async def delay_committed_reply(**kwargs):
        admitted = await original_register(**kwargs)
        inserted.set()
        await release_reply.wait()
        return admitted

    await _wait_for(lambda: registry._heartbeat.latest_renewed() is not None)
    owner_store.register = delay_committed_reply
    admission = asyncio.create_task(registry.register(agent, "first-turn", 1))
    try:
        await asyncio.wait_for(inserted.wait(), timeout=10)
        await gate.close()
        ticket = await peer_store.mark_turn(agent.agent_id, "first-turn")
        await asyncio.sleep(_PAST_HEALTHY_LEASE_SECONDS)
        assert await peer_store.reap_expired(
            ticket.generation_ids,
            lease_seconds=_HEALTHY_LEASE_SECONDS,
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
        gate.release()
        await asyncio.gather(admission, return_exceptions=True)
        await registry.close()
        await peer_store.close_lease_database()
        await owner_db.close()
        await peer_db.close()


@pytest.mark.asyncio
async def test_public_turn_binding_rejects_expired_local_owner_lease(
    tmp_path, monkeypatch
):
    """Waiting for the conversation lock cannot outlive request ownership.

    The binding's own lease check refuses it: the relay is stopped, so
    nothing else observes the lapsed lease before the binding does.
    """

    db, store = await _open_sqlite_stop_store(tmp_path / "binding-expired-lease.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    _record_fences(registry)
    registry.start()
    agent = _ReplicaAgent("did:test:binding-expired-lease")
    gate = _RenewalGate(monkeypatch)
    try:
        assert await registry.register(agent, "private-request", 1)
        await _stop_relay(registry)
        await gate.close()
        await asyncio.sleep(_PAST_HEALTHY_LEASE_SECONDS)
        # Past the lease, and nothing has fenced the owner yet.
        assert registry.fences == [] and registry._lease_lost is False

        with pytest.raises(InvocationSelfFencedError) as refused:
            await registry.bind_public_turn(
                agent,
                "public-turn",
                "private-request",
                1,
            )
        assert str(refused.value) == (
            "distributed Stop owner lease expired before turn binding"
        )
        assert len(registry.fences) == 1
        assert registry.fences[0][1].startswith("owner lease not renewed for ")
        assert registry._lease_lost is True
        row = await db.fetchone(
            "SELECT public_turn_digest FROM stop_active_invocations"
        )
        assert row == (None,)
    finally:
        gate.release()
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_public_turn_binding_rejects_lease_expiring_during_sql(
    tmp_path, monkeypatch
):
    """A slow binding reply cannot authorize cognition after lease expiry.

    The binding's own check after its SQL refuses it: the relay is stopped,
    so nothing else observes the lease lapsing while the reply is delayed.
    """

    db, store = await _open_sqlite_stop_store(tmp_path / "binding-reply-race.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    _record_fences(registry)
    registry.start()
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
    gate = _RenewalGate(monkeypatch)
    binding = None
    try:
        assert await registry.register(agent, "private-request", 1)
        await _stop_relay(registry)
        binding = asyncio.create_task(
            registry.bind_public_turn(
                agent,
                "public-turn",
                "private-request",
                1,
            )
        )
        await asyncio.wait_for(bound.wait(), timeout=10)
        await gate.close()
        await asyncio.sleep(_PAST_HEALTHY_LEASE_SECONDS)
        # Past the lease while the reply is delayed, and nothing has fenced.
        assert registry.fences == [] and registry._lease_lost is False
        release_reply.set()

        with pytest.raises(InvocationSelfFencedError) as refused:
            await binding
        assert str(refused.value) == (
            "distributed Stop owner lease expired during turn binding"
        )
        assert len(registry.fences) == 1
        assert registry.fences[0][1].startswith("owner lease not renewed for ")
        assert registry._lease_lost is True
    finally:
        release_reply.set()
        gate.release()
        if binding is not None:
            await asyncio.gather(binding, return_exceptions=True)
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_relay_compares_only_inventory_captured_before_poll(
    tmp_path, monkeypatch
):
    """A row admitted after a renewal's snapshot cannot look lease-lost."""

    db, store = await _open_sqlite_stop_store(tmp_path / "relay-admission-race.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=1.0,
    )
    registry.start()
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

    db, store = await _open_sqlite_stop_store(tmp_path / "relay-completion-race.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.01,
        owner_lease_seconds=1.0,
    )
    registry.start()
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
    caplog.set_level(logging.ERROR, logger="kestrel_sovereign.stop.invocation")
    db, store = await _open_sqlite_stop_store(tmp_path / "relay-lost-row.db")
    registry = DistributedInvocationRegistry(store, poll_seconds=0.05)
    registry.start()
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
    caplog.set_level(logging.ERROR, logger="kestrel_sovereign.stop.invocation")
    db, store = await _open_sqlite_stop_store(tmp_path / "relay-late-renewal.db")
    registry = DistributedInvocationRegistry(
        store,
        poll_seconds=0.05,
        owner_lease_seconds=_HEALTHY_LEASE_SECONDS,
    )
    registry.start()
    agent = _ReplicaAgent("did:test:relay-late-renewal")
    armed, release = threading.Event(), threading.Event()

    async def late_poll(original, store, owner_id, **kwargs):
        if armed.is_set():
            release.wait(timeout=30)
        return await original(store, owner_id, **kwargs)

    _patch_heartbeat_renewal(monkeypatch, late_poll)
    try:
        assert await registry.register(agent, "late-turn", 1)
        armed.set()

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

    db, store = await _open_sqlite_stop_store(tmp_path / "provisional-cleanup.db")
    registry = DistributedInvocationRegistry(store, poll_seconds=0.01)
    registry.start()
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
    store = None
    try:
        store = await open_distributed_invocation_store(db)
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
        try:
            if store is not None:
                await store.close_lease_database()
        finally:
            await db.close()


@pytest.mark.asyncio
async def test_exact_generation_stop_does_not_cancel_or_fence_reused_request(
    tmp_path,
):
    """A captured public-turn generation stays narrower than its request ID."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "exact-generation.db"))
    store = None
    try:
        store = await open_distributed_invocation_store(db)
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
        try:
            if store is not None:
                await store.close_lease_database()
        finally:
            await db.close()


@pytest.mark.asyncio
async def test_public_turn_stop_selects_its_durable_uuid_across_replicas(tmp_path):
    """Replica-local integer generations cannot identify distributed work."""

    db, store = await _open_sqlite_stop_store(tmp_path / "public-turn-uuid.db")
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
        try:
            await store.close_lease_database()
        finally:
            await db.close()


@pytest.mark.asyncio
async def test_distributed_store_preserves_whitespace_only_request_id(tmp_path):
    """Durable Stop accepts every opaque ID accepted by invocation entry."""

    db, store = await _open_sqlite_stop_store(tmp_path / "opaque-request-id.db")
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
        try:
            await store.close_lease_database()
        finally:
            await db.close()


@pytest.mark.asyncio
async def test_existing_distributed_schema_gains_public_turn_binding(tmp_path):
    """An additive migration upgrades databases created before the binding."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "legacy-stop-schema.db"))
    store = None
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

        store = await open_distributed_invocation_store(db)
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
        try:
            if store is not None:
                await store.close_lease_database()
        finally:
            await db.close()


@pytest.mark.asyncio
async def test_distributed_relay_cancels_only_ticketed_local_generation(tmp_path):
    """Relay delivery must retain the generation selected by mark_turn."""

    db, store = await _open_sqlite_stop_store(tmp_path / "relay-generation.db")
    registry = DistributedInvocationRegistry(store, poll_seconds=0.01)
    registry.start()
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


async def _observe_renewals(registry, count: int) -> None:
    """Wait until the relay has observed ``count`` more owner renewals."""

    seen = {id(registry._observed_renewal)}
    for _ in range(500):
        current = registry._observed_renewal
        if current is not None:
            seen.add(id(current))
        if len(seen) > count:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"the relay observed {len(seen) - 1} of {count} renewals")


@pytest.mark.asyncio
async def test_a_relayed_stop_mark_cancels_its_request_once_not_every_renewal(tmp_path):
    """#4821: the same mark re-cancelled a turn on every renewal.

    A stopped turn that kept running (its approval wait never saw the Stop)
    was cancelled and logged ten times a second, 12,552 times, because every
    renewal carries the mark again. Once a cancellation has landed the
    request stays marked cancelled, so later renewals deliver nothing.
    """

    db, store = await _open_sqlite_stop_store(tmp_path / "relay-once.db")
    registry = DistributedInvocationRegistry(store, poll_seconds=0.01)
    registry.start()
    agent = _ReplicaAgent("did:test:relay-once")
    agent.cancel_current_request = MagicMock(return_value=True)
    try:
        assert await registry.register(agent, "long-turn", 1)
        assert await registry.bind_public_turn(agent, "public-long-turn", "long-turn", 1)
        await store.mark_public_turn(agent.agent_id, "public-long-turn")
        await _wait_for(lambda: agent.cancel_current_request.called)

        await _observe_renewals(registry, 10)

        agent.cancel_current_request.assert_called_once_with(
            request_id="long-turn", generation=1,
        )
        assert registry._stop_delivered

        # The record of delivery goes with its generation.
        registry.complete_soon(agent, "long-turn", 1)
        await _wait_for(lambda: not registry._active)
        assert registry._stop_delivered == set()
    finally:
        await registry.close()
        await db.close()


@pytest.mark.asyncio
async def test_a_relayed_stop_mark_that_found_no_live_request_is_delivered_again(tmp_path):
    """Control for the test above: only a cancellation that landed counts."""

    db, store = await _open_sqlite_stop_store(tmp_path / "relay-retry.db")
    registry = DistributedInvocationRegistry(store, poll_seconds=0.01)
    registry.start()
    agent = _ReplicaAgent("did:test:relay-retry")
    agent.cancel_current_request = MagicMock(side_effect=[False, False, True])
    try:
        assert await registry.register(agent, "late-turn", 1)
        assert await registry.bind_public_turn(agent, "public-late-turn", "late-turn", 1)
        await store.mark_public_turn(agent.agent_id, "public-late-turn")
        await _wait_for(lambda: agent.cancel_current_request.call_count >= 3)

        await _observe_renewals(registry, 10)

        assert agent.cancel_current_request.call_count == 3
        assert registry._stop_delivered
    finally:
        await registry.close()
        await db.close()
    # Close forgets the delivery records of generations it did not complete.
    assert registry._stop_delivered == set()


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
