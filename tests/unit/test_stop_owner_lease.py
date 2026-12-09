"""The Distributed Stop owner lease in a table of its own (#4280).

Before #4280 the owner lease was ``heartbeat_at`` on every generation row,
renewed inside a write transaction on the host database. A renewal that waited
for that file's writer slot behind ordinary work let the lease lapse and
cancelled every in-flight turn on the host (six fences, 2026-11-16 to 11-28,
each with 0.8 to 2.1 s in ``slot_wait``). The lease is now one row per owner
identity in ``stop_owner_leases``: alone in its own file on SQLite, in the Stop
database on PostgreSQL. These are the regressions S1 to S21 the issue names;
S11 is ``test_stop_owner_renewal_phases.py``. Every case runs on both backends
unless it is marked SQLite.
"""

import asyncio
import logging
import os
import re
import sqlite3
import stat
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from kestrel_sovereign.agent.invocation import InvocationSelfFencedError
from kestrel_sovereign.execution_custody import ExecutionCommitOutcomeError
from kestrel_sovereign.host_features.storage import (
    prepare_host_database,
    stop_owner_lease_database_path,
)
from kestrel_sovereign.stop import (
    DistributedInvocationRegistry,
    DistributedInvocationStore,
    StopDisposition,
)
from kestrel_sovereign.stop import invocation as invocation_module
from kestrel_sovereign.stop.invocation import (
    StopOwnerLeaseStore,
    open_distributed_invocation_store,
)
from kestrel_sovereign.stop.owner_heartbeat import (
    LEASE_ENDED,
    LEASE_LAPSED,
    LEASE_MISSING,
    PHASE_CLOCK,
    PHASE_WRITE,
    THREAD_NAME,
    OwnerHeartbeat,
    OwnerLeaseOver,
    heartbeat_database_opener,
)
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.database_clock import (
    database_backend_type,
    database_clock,
    database_lease_cutoff_sql,
    database_now_sql,
    database_timestamp_text,
)
from tests.unit.test_distributed_stop_invocations import (
    _HEALTHY_LEASE_SECONDS,
    _HeartbeatThreadGate,
    _ManualClock,
    _PublishOverGate,
    _RenewalGate,
    _ReplicaAgent,
    _SelfFencingReplicaAgent,
    _patch_heartbeat_renewal,
    _record_fences,
    _spin_until,
    _stop_relay,
    _wait_for,
)
from tests.utils.postgres_schema import postgres_test_url

_LEASE = _HEALTHY_LEASE_SECONDS
_POLL = 0.02
# How late a fence or a delivery may be noticed: the relay looks every poll,
# and a loaded runner adds scheduling delay.
_SLACK = 0.3
# "Within one poll plus one relay" (M3), on a loaded runner: a renewal round
# trip and the relay's next look. Tests that assert it run on a lease longer
# than this, so the registry's own lapse can never stand in for the fence.
_PROMPT = 1.0
_PROMPT_LEASE = 2.0
_GAPS = (
    r"between the last two observed renewals the wall clock moved "
    r"([+-][0-9.]+) s and the monotonic clock ([+-][0-9.]+) s"
)
# A renewal that changed no row reads the clocks after its read-back, and its
# fence names the gaps from the last observed renewal to it (#4300).
_DECLINED_GAPS = (
    r"between the last observed renewal and the renewal that changed no row "
    r"the wall clock moved ([+-][0-9.]+) s and the monotonic clock "
    r"([+-][0-9.]+) s"
)


async def _no_schema(_database):
    """The Stop store's own ``ensure_schema`` creates what these tests use."""


class _StopDatabase:
    """Connections to one Stop database, on SQLite or PostgreSQL.

    Every connection, store and registry it opens is retired at teardown:
    registries first (each closes its store's lease database), then lease
    databases, then connections.
    """

    def __init__(self, backend: str, tmp_path):
        self.backend = backend
        self.path = tmp_path / "stop.db"
        self._url = postgres_test_url() if backend == "postgres" else None
        self._databases: list = []
        self._stores: list[DistributedInvocationStore] = []
        self._registries: list[DistributedInvocationRegistry] = []

    async def open(self):
        if self.backend == "sqlite":
            database = await AsyncDatabase.sqlite(
                str(self.path), schema_initializer=_no_schema
            )
        else:
            database = await AsyncDatabase.postgres(
                self._url,
                min_pool_size=1,
                max_pool_size=4,
                schema_initializer=_no_schema,
            )
        self._databases.append(database)
        return database

    async def open_file(self, path):
        """A SQLite connection to ``path``, closed at teardown."""

        database = await AsyncDatabase.sqlite(str(path), schema_initializer=_no_schema)
        self._databases.append(database)
        return database

    async def store(self):
        database = await self.open()
        store = await open_distributed_invocation_store(database)
        self._stores.append(store)
        await store.ensure_schema()
        return database, store

    async def owner(self, *, lease: float = _LEASE, start: bool = True, clock=None):
        database, store = await self.store()
        registry = DistributedInvocationRegistry(
            store, poll_seconds=_POLL, owner_lease_seconds=lease, clock=clock
        )
        self._registries.append(registry)
        _record_fences(registry)
        if start:
            registry.start()
            await _wait_for(
                lambda: registry._heartbeat.latest_accepted(registry._owner_id)
                is not None
            )
        return database, store, registry

    def registry(self, store, **kwargs) -> DistributedInvocationRegistry:
        """A registry over ``store`` (a waiter or peer), closed at teardown."""

        registry = DistributedInvocationRegistry(store, poll_seconds=_POLL, **kwargs)
        self._registries.append(registry)
        return registry

    async def close(self) -> None:
        failures: list[BaseException] = []
        closers = [registry.close for registry in reversed(self._registries)]
        closers += [store.close_lease_database for store in reversed(self._stores)]
        closers += [database.close for database in reversed(self._databases)]
        for close in closers:
            try:
                await close()
            except Exception as error:
                failures.append(error)
        if failures:
            raise failures[0]


@pytest.fixture(params=["sqlite", "postgres"])
async def stop_database(request, tmp_path):
    if request.param == "postgres" and not postgres_test_url():
        pytest.skip("TEST_POSTGRES_URL is required for the PostgreSQL case")
    opened = _StopDatabase(request.param, tmp_path)
    try:
        yield opened
    finally:
        await opened.close()


@pytest.fixture
async def sqlite_stop_database(tmp_path):
    opened = _StopDatabase("sqlite", tmp_path)
    try:
        yield opened
    finally:
        await opened.close()


def _suffix() -> str:
    return uuid4().hex


async def _admit(registry, agent, turn_id: str = "turn") -> str:
    assert await registry.register(agent, turn_id, 1)
    return registry._by_local_generation[(id(agent), turn_id, 1)]


async def _row_owner(database, generation_id: str, table: str):
    row = await database.fetchone(
        f"SELECT owner_id FROM {table} WHERE generation_id = ?", (generation_id,)
    )
    return None if row is None else str(row[0])


async def _wait_fence(registry, *, timeout: float = 10.0) -> float:
    """When the registry first fenced."""

    await _wait_for(lambda: bool(registry.fences), timeout=timeout)
    return registry.fences[0][0]


def _fence_reason(registry) -> str:
    return registry.fences[0][1]


def _no_fence(registry) -> str:
    """The assertion message when a registry that must not fence did."""

    return f"fenced: {registry.fences}"


class _HeldRenewals:
    """Hold one owner identity's next renewal attempt before its statement.

    Once armed, the attempt that enters waits for ``release`` and then raises,
    issuing no statement, as a heartbeat paused between attempts would. Any
    attempt after it raises too while ``failing`` is set.
    """

    def __init__(self, monkeypatch):
        self.armed = threading.Event()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.failing = threading.Event()
        self.owner_id: str | None = None
        _patch_heartbeat_renewal(monkeypatch, self._renew)

    async def _renew(self, original, store, owner_id, **kwargs):
        if self.armed.is_set() and owner_id == self.owner_id:
            self.armed.clear()
            self.entered.set()
            await asyncio.to_thread(self.release.wait, 10)
            raise ConnectionError("paused between attempts")
        if self.failing.is_set():
            raise ConnectionError("renewal store unavailable")
        return await original(store, owner_id, **kwargs)

    async def hold(self, owner_id: str) -> None:
        self.owner_id = owner_id
        self.entered.clear()
        self.armed.set()
        assert await asyncio.to_thread(self.entered.wait, 10)


@dataclass(frozen=True)
class _Attempt:
    """One renewal attempt the owner heartbeat issued, as the test saw it.

    ``began`` and ``finished`` are when it entered the renewal and returned;
    ``outcome`` is ``accepted``, the lease-over outcome it found, or the type
    name of what it raised. ``finished`` is ``None`` while it is out.
    """

    owner_id: str
    began: float
    finished: float | None = None
    outcome: str | None = None


class _RenewalAttempts:
    """Record every renewal attempt the owner heartbeat issues (#4318).

    An attempt that issues no statement (M2's lapse) never enters the
    renewal, so it is not recorded.
    """

    def __init__(self, monkeypatch):
        self._lock = threading.Lock()
        self._attempts: list[_Attempt] = []
        _patch_heartbeat_renewal(monkeypatch, self._renew)

    async def _renew(self, original, store, owner_id, **kwargs):
        with self._lock:
            index = len(self._attempts)
            self._attempts.append(_Attempt(owner_id, time.monotonic()))
        outcome = "accepted"
        try:
            result = await original(store, owner_id, **kwargs)
            if isinstance(result, OwnerLeaseOver):
                outcome = result.outcome
            return result
        except BaseException as error:
            outcome = type(error).__name__
            raise
        finally:
            with self._lock:
                self._attempts[index] = replace(
                    self._attempts[index], finished=time.monotonic(), outcome=outcome
                )

    def out_since(self, instant: float) -> list[_Attempt]:
        """Every attempt that was out at ``instant`` or began after it."""

        with self._lock:
            return [
                attempt
                for attempt in self._attempts
                if attempt.finished is None or attempt.finished > instant
            ]


async def _lease_row(store, owner_id: str):
    return await store.lease.read(owner_id)


async def _move_lease_back(store, owner_id: str, seconds: float) -> None:
    row = await store.lease.read(owner_id)
    moved = datetime.fromisoformat(row.renewed_at) - timedelta(seconds=seconds)
    await store.lease_db.execute(
        "UPDATE stop_owner_leases SET renewed_at = ? WHERE owner_id = ?",
        (database_timestamp_text(store.lease_db, moved), owner_id),
    )


def _jump_clock_readings(monkeypatch, seconds: float) -> None:
    """Every renewal's clock reading reads ``seconds`` later from now on."""

    read_clock = invocation_module.database_clock

    async def jumped(database):
        return await read_clock(database) + timedelta(seconds=seconds)

    monkeypatch.setattr(invocation_module, "database_clock", jumped)


# --------------------------------------------------------------------------
# Step 0, item 1 (C5): both files are WAL as the heartbeat opens them, and the
# inventory read runs on a backend the heartbeat thread opened.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_step0_the_host_and_lease_files_are_wal_as_the_heartbeat_opens_them(
    tmp_path,
):
    host_dir = tmp_path / "host-data"
    host_dir.mkdir(mode=0o700)
    host_path = prepare_host_database(str(host_dir / "host-features.db"))
    observed: dict[str, object] = {}

    async def renew(databases, _owner_id):
        observed["lease_mode"] = await databases.lease.fetchval("PRAGMA journal_mode")
        observed["stop_mode"] = await databases.stop.fetchval("PRAGMA journal_mode")
        observed["lease_path"] = databases.lease.backend.db_path
        observed["stop_path"] = databases.stop.backend.db_path
        observed["distinct"] = (
            databases.lease.backend is not databases.stop.backend
            and databases.stop.backend is not host.backend
            and databases.lease.backend is not store.lease_db.backend
        )
        observed["thread"] = threading.current_thread().name

    retired = None
    host = await AsyncDatabase.sqlite(str(host_path))
    try:
        store = await open_distributed_invocation_store(host)
        try:
            await store.ensure_schema()
            heartbeat = OwnerHeartbeat(
                heartbeat_database_opener(store._db, store.lease_db),
                renew,
                interval_seconds=0.05,
            )
            heartbeat.start("step-0-owner")
            try:
                await _wait_for(lambda: heartbeat.latest() is not None)
            finally:
                retired = await heartbeat.stop(timeout=10)
        finally:
            await store.close_lease_database()
    finally:
        await host.close()
    assert retired
    assert observed["lease_mode"] == "wal", observed
    assert observed["stop_mode"] == "wal", observed
    assert observed["lease_path"] == str(stop_owner_lease_database_path(host_path))
    assert observed["stop_path"] == str(host_path)
    assert observed["distinct"] is True
    assert observed["thread"] == THREAD_NAME


# --------------------------------------------------------------------------
# S1, S1(b): a held host-database writer (or a generation row lock) no
# longer holds the renewal back.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s1_a_held_stop_database_lock_does_not_fence_and_a_later_mark_arrives(
    stop_database, monkeypatch
):
    """A writer holding the Stop database (on PostgreSQL, a lock on the
    owner's generation row) holds no renewal back, so it cannot fence the
    owner. The test waits, with the lock held, for the heartbeat's renewals
    to go through it, two leases' worth: it does not bet a 0.5 s lease on no
    commit taking that long (#4318). On PostgreSQL it also asserts that no
    session waited on the held lock; on SQLite a write waiting for the held
    writer slot fails or never returns while it is held, which the progress
    check sees. A lapse a slow runner causes is not the lock's, so it is
    allowed; any fence must be such a lapse. A Stop mark committed after the
    hold is delivered through a renewal."""

    attempts = _RenewalAttempts(monkeypatch)
    database, store, registry = await stop_database.owner()
    heartbeat = registry._heartbeat
    agent = _ReplicaAgent(f"did:test:s1-{_suffix()}")
    # Each cancellation, with the renewal the registry last observed.
    cancelled = []
    agent.cancel_current_request = MagicMock(
        side_effect=lambda **kwargs: cancelled.append(
            (kwargs, registry._observed_renewal)
        )
        or True
    )
    generation_id = await _admit(registry, agent)
    peer_database, peer = await stop_database.store()
    holder = transaction = None
    try:
        if stop_database.backend == "sqlite":
            holder = sqlite3.connect(
                str(stop_database.path),
                isolation_level=None,
                timeout=5,
                check_same_thread=False,
            )
            holder.execute("BEGIN IMMEDIATE")
        else:
            import asyncpg

            args, kwargs = database.backend.independent_connection_recipe()
            holder = await asyncpg.connect(*args, **kwargs)
            starting = holder.transaction()
            await starting.start()
            transaction = starting
            await holder.execute(
                "SELECT 1 FROM stop_active_invocations WHERE generation_id = $1 "
                "FOR UPDATE",
                generation_id,
            )
        held_at = time.monotonic()

        def state() -> str:
            return (
                "the heartbeat: "
                f"{heartbeat.describe(time.monotonic(), _LEASE)}; renewal "
                f"attempts out since the lock was taken: "
                f"{attempts.out_since(held_at)}; fences: {registry.fences}"
            )

        def through(attempt) -> bool:
            return attempt.outcome == "accepted" and attempt.began > held_at + 2 * _LEASE

        # On PostgreSQL the database says whether anything waited on the held
        # lock: nothing in this test may, so a renewal it delayed, then let
        # through, is caught however fast the runner is.
        waiters: list[int] = []
        sampling = asyncio.Event()

        async def sample_waiters() -> None:
            holder_pid = holder.get_server_pid()
            while not sampling.is_set():
                waiting = int(
                    await peer_database.fetchval(
                        "SELECT count(*) FROM pg_stat_activity "
                        "WHERE ? = ANY(pg_blocking_pids(pid))",
                        (holder_pid,),
                    )
                )
                if waiting:
                    waiters.append(waiting)
                await asyncio.sleep(_POLL)

        sampler = (
            asyncio.create_task(sample_waiters())
            if stop_database.backend == "postgres"
            else None
        )
        try:
            await _wait_for(
                lambda: any(through(attempt) for attempt in attempts.out_since(held_at)),
                cause=lambda: (
                    "no renewal that began two leases into the held lock was "
                    f"accepted while it was held; {state()}"
                ),
            )
        finally:
            sampling.set()
            if sampler is not None:
                await sampler
        assert not waiters, (
            f"sessions waited on the held lock while it was held: {waiters}; "
            f"{state()}"
        )
        # Attempts are sequential: every one out during the hold, up to that
        # renewal, has finished. Each went through the lock.
        out = attempts.out_since(held_at)
        progressed = next(attempt for attempt in out if through(attempt))
        held_back = [
            attempt
            for attempt in out
            if attempt.began <= progressed.began and attempt.outcome != "accepted"
        ]
        assert not held_back, f"the held lock held renewals back; {state()}"
        # A fence meanwhile can only be a lapse a slow runner caused.
        assert all(
            reason.startswith("owner lease not renewed for ")
            for _at, reason in registry.fences
        ), state()
        if stop_database.backend == "sqlite":
            holder.rollback()
            holder.close()
        else:
            try:
                await transaction.rollback()
            finally:
                await holder.close()
        holder = None

        # A turn admitted after the hold, under whichever owner then holds the
        # lease, gets the mark through a renewal's inventory.
        after_hold_id = await _admit(registry, agent, "after-hold")
        await peer.mark_turn(agent.agent_id, "after-hold")

        def delivered():
            return next(
                (
                    entry
                    for entry in cancelled
                    if entry[0].get("request_id") == "after-hold"
                ),
                None,
            )

        await _wait_for(
            lambda: delivered() is not None,
            cause=lambda: f"the Stop mark was never delivered; {state()}",
        )
        call, carrier = delivered()
        assert call == {"request_id": "after-hold", "generation": 1}
        assert (
            carrier is not None
            and after_hold_id in carrier.poll.stop_generation_ids
        ), f"the turn was cancelled, not by a renewal carrying its mark; {state()}"
    finally:
        if holder is not None:
            if stop_database.backend == "sqlite":
                holder.rollback()
                holder.close()
            else:
                try:
                    if transaction is not None:
                        await transaction.rollback()
                finally:
                    await holder.close()


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s1b_an_autocommit_write_blocked_on_the_host_file_does_not_hold_renewals(
    sqlite_stop_database,
):
    """The inventory read runs on the heartbeat's own backend: a write queued
    on the server's host backend behind a held writer slot holds that
    backend's lock, and renewals still finish while it waits (C5, C6)."""

    database, _store, registry = await sqlite_stop_database.owner()
    agent = _ReplicaAgent(f"did:test:s1b-{_suffix()}")
    await database.execute("CREATE TABLE s1b_probe (value INTEGER)")
    await _admit(registry, agent)
    holder = sqlite3.connect(
        str(sqlite_stop_database.path),
        isolation_level=None,
        timeout=5,
        check_same_thread=False,
    )
    write = None
    written = None
    try:
        holder.execute("BEGIN IMMEDIATE")
        write = asyncio.create_task(
            database.execute("INSERT INTO s1b_probe (value) VALUES (1)")
        )
        # Let the write reach the backend, where it waits for the slot.
        await asyncio.sleep(5 * _POLL)
        assert not write.done()
        pending_since = time.monotonic()
        while time.monotonic() - pending_since < 3 * _LEASE:
            assert not registry.fences, _no_fence(registry)
            await asyncio.sleep(_POLL)
        accepted = registry._heartbeat.latest_accepted(registry._owner_id)
        ending = time.monotonic()
        assert accepted.started > pending_since + 2 * _LEASE
        assert accepted.finished < ending
        assert not write.done()
    finally:
        holder.rollback()
        holder.close()
        if write is not None:
            written = await asyncio.wait_for(write, timeout=10)
    assert written == 1
    assert not registry.fences, _no_fence(registry)


# --------------------------------------------------------------------------
# S2: a lapse fences whichever thread runs first, and a declaration is seen
# by the owner's next renewal.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s2a_the_registry_observes_a_paused_heartbeat_first(
    stop_database, monkeypatch
):
    held = _HeldRenewals(monkeypatch)
    _database, store, registry = await stop_database.owner()
    agent = _ReplicaAgent(f"did:test:s2a-registry-{_suffix()}")
    await _admit(registry, agent)
    owner_id = registry._owner_id
    # Two observed renewals, so the fence can name the clocks' gaps.
    await _wait_for(lambda: registry._clock_gaps is not None)
    try:
        await held.hold(owner_id)
        held_at = time.monotonic()
        before = await _lease_row(store, owner_id)
        held_attempt = registry._heartbeat.latest()

        await _wait_fence(registry)

        # The registry's own test fenced: the held attempt had not finished,
        # so the heartbeat had published nothing since, no lapse included.
        assert registry._heartbeat.latest() is held_attempt
        assert registry._heartbeat.lease_over(owner_id) is None
        assert _fence_reason(registry).startswith("owner lease not renewed for ")
        assert re.search(_GAPS, _fence_reason(registry))
        held.release.set()
        await asyncio.sleep(25 * _POLL)
        # That identity is never renewed again.
        after = await _lease_row(store, owner_id)
        assert after.renewed_at == before.renewed_at and not after.ended
        assert registry._heartbeat.latest_accepted(owner_id).started < held_at
    finally:
        held.release.set()


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s2a_a_heartbeat_released_first_lapses_while_the_loop_is_held(
    stop_database, monkeypatch
):
    """M2: the heartbeat's own gap fences even when its next attempt runs
    before the registry can observe anything."""

    held = _HeldRenewals(monkeypatch)
    _database, store, registry = await stop_database.owner()
    agent = _ReplicaAgent(f"did:test:s2a-heartbeat-{_suffix()}")
    await _admit(registry, agent)
    owner_id = registry._owner_id
    heartbeat = registry._heartbeat
    held.failing.set()
    # The lease row as the last accepted renewal left it: one failed attempt
    # has followed it.
    await _wait_for(
        lambda: heartbeat.latest().owner_id == owner_id
        and heartbeat.latest().failure == "ConnectionError"
    )
    before = await _lease_row(store, owner_id)
    released = threading.Timer(_LEASE + 0.1, held.failing.clear)
    released.start()
    try:
        # The loop is held past the lease, and well past the heartbeat's
        # release; the heartbeat has already found the lapse before the loop
        # runs.
        time.sleep(_LEASE + 1.0)
        assert not held.failing.is_set()
        assert heartbeat.lease_over(owner_id).over.outcome == "lapsed"
        assert not registry._lease_lost
        registry._observe_owner_heartbeat()

        assert registry._lease_lost
        assert _fence_reason(registry).startswith("owner lease not renewed for ")
        await asyncio.sleep(25 * _POLL)
        after = await _lease_row(store, owner_id)
        assert after.renewed_at == before.renewed_at and not after.ended
    finally:
        released.cancel()
        held.failing.clear()


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s2b_a_committed_declaration_fences_the_owner_at_its_next_renewal(
    stop_database,
):
    # A lease longer than the promptness bound: only the declaration, seen by
    # the owner's next renewal, can fence inside it.
    _database, store, registry = await stop_database.owner(lease=_PROMPT_LEASE)
    agent = _ReplicaAgent(f"did:test:s2b-{_suffix()}")
    await _admit(registry, agent)
    owner_id = registry._owner_id
    _peer_database, peer = await stop_database.store()
    # Two observed renewals, so the fence can name the clocks' gaps.
    await _wait_for(lambda: registry._clock_gaps is not None)

    await peer.lease_db.execute(
        "UPDATE stop_owner_leases SET ended_at = renewed_at WHERE owner_id = ?",
        (owner_id,),
    )
    declared_at = time.monotonic()
    fenced_at = await _wait_fence(registry)

    assert fenced_at - declared_at < _PROMPT
    assert _fence_reason(registry).startswith("owner lease was declared ended")
    # The gaps run to the renewal that changed no row, which read the clocks
    # after its read-back (#4300).
    assert re.search(_DECLINED_GAPS + "$", _fence_reason(registry)), (
        _fence_reason(registry)
    )
    over = registry._heartbeat.lease_over(owner_id).over
    assert over.outcome == LEASE_ENDED and over.clock is not None
    # Its renewal changed nothing: the row is as the declaration left it.
    row = await peer.lease.read(owner_id)
    assert row.ended and row.renewed_at == row.ended_at


# --------------------------------------------------------------------------
# S3: the declaration is a compare-and-swap on the renewed_at text it read.
# --------------------------------------------------------------------------


async def _lease_owner_with_generation(store, *, stale: bool):
    suffix = _suffix()
    owner_id, generation_id = f"owner-{suffix}", f"generation-{suffix}"
    assert await store.register(
        generation_id=generation_id,
        agent_id=f"did:test:agent-{suffix}",
        turn_id=f"turn-{suffix}",
        owner_id=owner_id,
        request_generation=1,
    )
    await store.lease.insert_if_absent(owner_id)
    if stale:
        await store.lease_db.execute(
            "UPDATE stop_owner_leases SET renewed_at = ? WHERE owner_id = ?",
            ("2000-01-01T00:00:00.000+00:00", owner_id),
        )
    return owner_id, generation_id


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s3a_a_renewal_after_the_declarer_read_makes_it_change_nothing(
    stop_database, monkeypatch
):
    database, store = await stop_database.store()
    owner_id, generation_id = await _lease_owner_with_generation(store, stale=True)
    original = StopOwnerLeaseStore.declare_ended

    async def renewed_first(lease, owner, observed, **kwargs):
        # The owner renews between the declarer's read and its declaration.
        assert await StopOwnerLeaseStore(lease.db).renew(owner) == 1
        return await original(lease, owner, observed, **kwargs)

    monkeypatch.setattr(StopOwnerLeaseStore, "declare_ended", renewed_first)

    assert await store.reap_expired((generation_id,), lease_seconds=_LEASE) == ()
    assert not (await store.lease.read(owner_id)).ended
    assert await _row_owner(database, generation_id, "stop_active_invocations") == owner_id
    assert await _row_owner(database, generation_id, "stop_unresolved_invocations") is None


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s3b_a_declaration_that_committed_first_makes_the_renewal_change_nothing(
    stop_database,
):
    _database, store = await stop_database.store()
    owner_id, generation_id = await _lease_owner_with_generation(store, stale=True)

    assert await store.reap_expired((generation_id,), lease_seconds=_LEASE) == (
        generation_id,
    )
    over = await store.poll_owner(owner_id, insert=False)

    assert isinstance(over, OwnerLeaseOver) and over.outcome == LEASE_ENDED
    assert await store.lease.renew(owner_id) == 0
    row = await store.lease.read(owner_id)
    assert row.ended and row.renewed_at == "2000-01-01T00:00:00.000+00:00"


# --------------------------------------------------------------------------
# S4, S5: a waiting Stop reaps a frozen owner after one lease, never a
# renewing one.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s4_a_stop_waiting_three_leases_does_not_reap_a_renewing_owner(
    stop_database,
):
    database, _store, registry = await stop_database.owner()
    agent = _ReplicaAgent(f"did:test:s4-{_suffix()}")
    generation_id = await _admit(registry, agent)
    _peer_database, peer_store = await stop_database.store()
    peer = stop_database.registry(peer_store, owner_lease_seconds=_LEASE)

    ticket = await peer.request_turn(agent.agent_id, "turn")
    disposition = await peer.wait_for_stop(ticket, timeout_seconds=3 * _LEASE)

    assert disposition is StopDisposition.UNREACHABLE
    assert await _row_owner(database, generation_id, "stop_active_invocations") == (
        registry._owner_id
    )
    assert await _row_owner(database, generation_id, "stop_unresolved_invocations") is None
    assert not (await peer_store.lease.read(registry._owner_id)).ended
    assert not registry.fences, _no_fence(registry)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s5_a_frozen_owner_is_reaped_one_lease_after_its_last_renewal(
    stop_database, monkeypatch
):
    gate = _RenewalGate(monkeypatch)
    database, _store, registry = await stop_database.owner()
    agent = _ReplicaAgent(f"did:test:s5-{_suffix()}")
    generation_id = await _admit(registry, agent)
    _peer_database, peer = await stop_database.store()
    try:
        await gate.close()
        last = registry._heartbeat.latest_accepted(registry._owner_id)
        while True:
            reaped = await peer.reap_expired((generation_id,), lease_seconds=_LEASE)
            if reaped:
                reaped_at = time.monotonic()
                break
            assert time.monotonic() - last.finished < _LEASE + 2.0
            await asyncio.sleep(_POLL)

        assert reaped == (generation_id,)
        assert reaped_at - last.started >= _LEASE - 0.05
        assert reaped_at - last.finished < _LEASE + _SLACK
        assert await _row_owner(database, generation_id, "stop_unresolved_invocations")
        assert (await peer.lease.read(registry._owner_id)).ended
    finally:
        gate.release()


# --------------------------------------------------------------------------
# S6: an accepted renewal needs the inventory read as well as the lease write.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s6_an_inventory_read_failing_past_the_lease_fences(
    stop_database, monkeypatch
):
    _database, store, registry = await stop_database.owner()
    agent = _ReplicaAgent(f"did:test:s6-{_suffix()}")
    await _admit(registry, agent)
    owner_id = registry._owner_id
    failing = threading.Event()
    original = DistributedInvocationStore._owner_inventory

    async def inventory(self, owner, **kwargs):
        if failing.is_set() and threading.current_thread().name == THREAD_NAME:
            raise OSError("inventory read failed")
        return await original(self, owner, **kwargs)

    monkeypatch.setattr(DistributedInvocationStore, "_owner_inventory", inventory)
    heartbeat = registry._heartbeat
    try:
        failing.set()
        await _wait_for(
            lambda: registry.fences or heartbeat.latest().failure == "OSError"
        )
        failed_from = heartbeat.latest().started
        # The failing read fails the attempt; it does not fence by itself.
        await asyncio.sleep(5 * _POLL)
        assert not registry.fences, _fence_reason(registry)
        before = await _lease_row(store, owner_id)
        await _wait_fence(registry)

        assert _fence_reason(registry).startswith("owner lease not renewed for ")
        # No attempt was accepted once the inventory failed, though the lease
        # writes themselves kept committing.
        assert heartbeat.latest_accepted(owner_id).started < failed_from
        assert (await _lease_row(store, owner_id)).renewed_at != before.renewed_at
    finally:
        failing.clear()


# --------------------------------------------------------------------------
# S7 (SQLite): the lease file is private from its creation.
# --------------------------------------------------------------------------


class _CreationModes:
    """What a set of files' modes were as they came into existence.

    ``os.open`` records the mode of each watched file a call created, read
    from the new descriptor before anything can change it. ``os.fchmod`` and
    ``os.chmod`` record any change of a watched file's mode that was not from
    ``0600`` to ``0600``: a file created looser and restricted afterwards was
    not private from its creation. SQLite creates the WAL and SHM files itself
    with the main file's mode at that moment, so a main file that was ``0600``
    from creation and never chmodded from another mode gives them ``0600``.
    """

    def __init__(self, monkeypatch, watched):
        self.watched = {Path(member) for member in watched}
        self.created: dict[Path, int] = {}
        self.changed: list[tuple[Path, int, int]] = []
        real_open, real_fchmod, real_chmod = os.open, os.fchmod, os.chmod

        def recording_open(path, flags, mode=0o777, *args, **kwargs):
            member = None if isinstance(path, int) else Path(os.fspath(path))
            existed = member in self.watched and os.path.lexists(member)
            fd = real_open(path, flags, mode, *args, **kwargs)
            if member in self.watched and flags & os.O_CREAT and not existed:
                self.created[member] = stat.S_IMODE(os.fstat(fd).st_mode)
            return fd

        def recording_fchmod(fd, mode):
            self._note(os.fstat(fd), mode)
            return real_fchmod(fd, mode)

        def recording_chmod(path, mode, *args, **kwargs):
            try:
                self._note(os.stat(path), mode)
            except (OSError, TypeError):
                pass
            return real_chmod(path, mode, *args, **kwargs)

        monkeypatch.setattr(os, "open", recording_open)
        monkeypatch.setattr(os, "fchmod", recording_fchmod)
        monkeypatch.setattr(os, "chmod", recording_chmod)

    def _note(self, target: os.stat_result, mode: int) -> None:
        for member in self.watched:
            try:
                found = os.stat(member)
            except OSError:
                continue
            if (found.st_dev, found.st_ino) != (target.st_dev, target.st_ino):
                continue
            before = stat.S_IMODE(target.st_mode)
            if before != 0o600 or stat.S_IMODE(mode) != 0o600:
                self.changed.append((member, before, stat.S_IMODE(mode)))


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s7_the_lease_file_and_its_wal_and_shm_are_private(tmp_path, monkeypatch):
    from kestrel_sovereign.host_features.storage import HostStorageError

    previous = os.umask(0o022)
    lease_path = stop_owner_lease_database_path(tmp_path / "host.db")
    family = [lease_path, *(lease_path.with_name(lease_path.name + suffix) for suffix in ("-wal", "-shm"))]
    try:
        # Private from creation (F3): under a 022 umask the main file is
        # created 0600, never created looser and restricted afterwards.
        with monkeypatch.context() as watching:
            modes_at_creation = _CreationModes(watching, family)
            host = await AsyncDatabase.sqlite(str(tmp_path / "host.db"))
            try:
                store = await open_distributed_invocation_store(host)
                try:
                    await store.lease.insert_if_absent("s7-owner")
                    assert await store.lease.renew("s7-owner") == 1
                    modes = {
                        member: stat.S_IMODE(member.stat().st_mode)
                        for member in family
                    }
                finally:
                    await store.close_lease_database()
            finally:
                await host.close()
        assert modes_at_creation.created == {lease_path: 0o600}, (
            modes_at_creation.created
        )
        assert modes_at_creation.changed == [], modes_at_creation.changed
        assert modes == {member: 0o600 for member in family}, modes

        # A lease file a looser process left behind is restricted on open.
        lease_path.chmod(0o644)
        host = await AsyncDatabase.sqlite(str(tmp_path / "host.db"))
        try:
            store = await open_distributed_invocation_store(host)
            try:
                reopened = stat.S_IMODE(lease_path.stat().st_mode)
            finally:
                await store.close_lease_database()
        finally:
            await host.close()
        assert reopened == 0o600

        # The directory must already be private: it is never chmodded.
        shared = tmp_path / "shared"
        shared.mkdir(mode=0o755)
        shared.chmod(0o755)
        host = await AsyncDatabase.sqlite(str(shared / "host.db"))
        try:
            with pytest.raises(HostStorageError, match="must have mode 0700"):
                await open_distributed_invocation_store(host)
        finally:
            await host.close()
        assert not stop_owner_lease_database_path(shared / "host.db").exists()
    finally:
        os.umask(previous)


# --------------------------------------------------------------------------
# S8 to S10: a clock discontinuity, with and without a Stop waiting.
# --------------------------------------------------------------------------


async def _turning_owner(stop_database, *, lease: float = _LEASE, clock=None):
    database, store, registry = await stop_database.owner(lease=lease, clock=clock)
    agent = _SelfFencingReplicaAgent(f"did:test:clock-{_suffix()}")
    registry.attach(agent)
    turn = asyncio.create_task(agent.run_turn("clock-turn"))
    try:
        await asyncio.wait_for(agent.operation_started.wait(), timeout=10)
        (generation_id,) = tuple(registry._active)
        # Two observed renewals, so a fence can name the clocks' gaps.
        await _wait_for(lambda: registry._clock_gaps is not None)
    except BaseException:
        # The caller's ``try`` has not begun: retire the turn here.
        await _finish(agent, turn)
        raise
    return database, store, registry, agent, turn, generation_id


async def _finish(agent, turn) -> None:
    agent.release_operation.set()
    await asyncio.gather(turn, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s8_a_wall_clock_jump_with_no_stop_waiting_fences_nothing(
    stop_database, monkeypatch
):
    gate = _RenewalGate(monkeypatch)
    _database, store, registry, agent, turn, _generation_id = await _turning_owner(
        stop_database
    )
    folded = []
    fold = registry._fold_clock_reading

    def recording_fold(renewal):
        fold(renewal)
        folded.append(registry._clock_gaps)

    registry._fold_clock_reading = recording_fold
    try:
        await gate.close()
        await _move_lease_back(store, registry._owner_id, 5.0)
        _jump_clock_readings(monkeypatch, 5.0)
        gate.open()
        # The registry sees the jump: the wall clock moved 5 s, the monotonic
        # clock a fraction of a lease.
        await _wait_for(
            lambda: any(gaps is not None and gaps.discontinuity for gaps in folded)
        )
        assert not registry.fences, _no_fence(registry)
        jump = next(gaps for gaps in folded if gaps is not None and gaps.discontinuity)
        assert jump.wall_seconds >= 5.0
        assert jump.monotonic_seconds < _LEASE
        await asyncio.sleep(3 * _LEASE)

        assert not registry.fences, _no_fence(registry)
        agent.release_operation.set()
        assert await asyncio.wait_for(turn, timeout=10) == "clock-turn"
        assert not registry.fences, _no_fence(registry)
    finally:
        gate.release()
        await _finish(agent, turn)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s9_a_wall_clock_jump_with_a_stop_declaring_first_fences_as_declared(
    stop_database, monkeypatch
):
    # A lease long enough that the parked heartbeat cannot lapse first, and
    # longer than the promptness bound.
    lease = _PROMPT_LEASE
    gate = _RenewalGate(monkeypatch)
    database, store, registry, agent, turn, generation_id = await _turning_owner(
        stop_database, lease=lease
    )
    _peer_database, peer = await stop_database.store()
    owner_id = registry._owner_id
    try:
        await gate.close()
        await _move_lease_back(store, owner_id, 5.0)
        _jump_clock_readings(monkeypatch, 5.0)
        # The waiting Stop's declaration commits before the owner's renewal.
        assert await peer.reap_expired((generation_id,), lease_seconds=lease) == (
            generation_id,
        )
        # The declaration moved the generation to the unresolved ledger. Read
        # it now, while the renewal is parked and the turn cannot end: once
        # the fence cancels the turn, the owner's own completion settlement
        # deletes the unresolved row, so a read after the fence races it.
        assert await _row_owner(
            database, generation_id, "stop_unresolved_invocations"
        ) == owner_id
        assert await _row_owner(
            database, generation_id, "stop_active_invocations"
        ) is None
        gate.open()
        opened_at = time.monotonic()

        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(turn, timeout=10)
        assert registry.fences[0][0] - opened_at < _PROMPT
        reason = _fence_reason(registry)
        assert reason.startswith("owner lease was declared ended"), reason
        # The jump is named (#4300): the renewal that changed no row read the
        # clocks after its read-back, and the gaps run from the last renewal
        # before the jump to it. Before #4300 they were the two renewals
        # before the jump, with no discontinuity.
        gaps = re.search(_DECLINED_GAPS + ": clock discontinuity$", reason)
        assert gaps is not None, reason
        assert float(gaps.group(1)) >= 5.0, reason
        assert registry._heartbeat.lease_over(owner_id).over.clock is not None
        # Nothing put the generation back.
        assert await _row_owner(
            database, generation_id, "stop_active_invocations"
        ) is None
    finally:
        gate.release()
        await _finish(agent, turn)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.parametrize("jump_seconds", [0.0, 5.0])
async def test_s10_a_lost_generation_fences_naming_both_clock_gaps(
    stop_database, monkeypatch, jump_seconds
):
    # A lease long enough that the parked heartbeat cannot lapse first.
    lease = 2.0
    gate = _RenewalGate(monkeypatch)
    database, _store, registry, agent, turn, generation_id = await _turning_owner(
        stop_database, lease=lease
    )
    try:
        await gate.close()
        if jump_seconds:
            _jump_clock_readings(monkeypatch, jump_seconds)
        await database.execute(
            "DELETE FROM stop_active_invocations WHERE generation_id = ?",
            (generation_id,),
        )
        gate.open()

        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(turn, timeout=10)
        reason = _fence_reason(registry)
        assert reason.startswith(
            "durable generation was lost: the owner heartbeat's renewal found "
            "it removed; "
        ), reason
        gaps = re.search(_GAPS + "(: clock discontinuity)?$", reason)
        assert gaps is not None, reason
        assert float(gaps.group(1)) >= jump_seconds
        assert float(gaps.group(2)) < lease
        assert (gaps.group(3) is not None) is bool(jump_seconds), reason
    finally:
        gate.release()
        await _finish(agent, turn)


# --------------------------------------------------------------------------
# S12: a blocked loop with an on-time heartbeat fences nothing.
# --------------------------------------------------------------------------

# S12 blocks the loop for three leases of the lease clock, a quarter lease at
# a time (#4340).
_S12_STEP = _LEASE / 4
_S12_STEPS = 12


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s12_a_loop_blocked_three_leases_with_an_on_time_heartbeat_fences_nothing(
    stop_database,
):
    """A loop blocked for three leases fences nothing while the heartbeat
    renews on time; the renewals it made are folded in once the loop runs.

    The lease clock is the test's (#4340): it moves a quarter lease at a
    time, and only once the heartbeat has accepted a renewal that began at
    the instant it last moved to. So the heartbeat is on time however long a
    real commit takes, and the only lease age is the three leases the loop
    was blocked for. Before #4340 a single commit of about a lease on a slow
    runner lapsed the identity (M2) and fenced the owner.
    """

    clock = _ManualClock()
    _database, _store, registry, agent, turn, generation_id = await _turning_owner(
        stop_database, clock=clock
    )
    heartbeat = registry._heartbeat
    owner_id = registry._owner_id
    folded = registry._renewed_at[generation_id]

    def accepted_since(instant: float) -> bool:
        renewal = heartbeat.latest_accepted(owner_id)
        return renewal is not None and renewal.started >= instant

    try:
        # The loop is blocked from here until the loop below ends: nothing on
        # it folds a renewal or judges the lease meanwhile.
        blocked_from = time.monotonic()
        for _ in range(_S12_STEPS):
            moved_to = clock.advance(_S12_STEP)
            _spin_until(
                lambda: accepted_since(moved_to)
                or heartbeat.lease_over(owner_id) is not None,
                cause=lambda: (
                    "the heartbeat accepted no renewal that began at the lease "
                    f"clock's latest instant: "
                    f"{heartbeat.describe(clock(), _LEASE)}"
                ),
            )
            over = heartbeat.lease_over(owner_id)
            assert over is None, over.over.reason
        # The loop stays blocked for three leases of real time too, so
        # anything still judged on the loop's own time sees the full block.
        # This sleep adds no age on the lease clock.
        time.sleep(max(0.0, blocked_from + 3 * _LEASE - time.monotonic()))
        # The lease the loop folded in before the block is three leases old:
        # had the renewals made during it not been folded in, the next
        # observation would fence.
        assert clock() - folded >= 3 * _LEASE
        # Once the loop runs, the relay observes at the blocked clock's end.
        await _wait_for(
            lambda: registry._observed_at == clock(),
            cause=lambda: f"the relay did not observe the heartbeat; {_no_fence(registry)}",
        )

        assert not registry.fences, _no_fence(registry)
        assert registry._renewed_at[generation_id] == clock()
        assert not turn.done()
        agent.release_operation.set()
        assert await asyncio.wait_for(turn, timeout=10) == "clock-turn"
        assert not registry.fences, _no_fence(registry)
    finally:
        await _finish(agent, turn)


# --------------------------------------------------------------------------
# S13, S20, S21: an owner with no lease row (one before #4280).
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s13_a_lease_less_generation_a_lease_old_is_retired_and_the_stop_unreachable(
    stop_database,
):
    database, store = await stop_database.store()
    suffix = _suffix()
    owner_id, generation_id = f"old-owner-{suffix}", f"old-generation-{suffix}"
    agent_id, turn_id = f"did:test:s13-{suffix}", f"turn-{suffix}"
    assert await store.register(
        generation_id=generation_id,
        agent_id=agent_id,
        turn_id=turn_id,
        owner_id=owner_id,
        request_generation=1,
    )
    lease_old = await database_clock(database) - timedelta(seconds=_LEASE + 0.2)
    await database.execute(
        "UPDATE stop_active_invocations SET heartbeat_at = ? WHERE generation_id = ?",
        (database_timestamp_text(database, lease_old), generation_id),
    )
    waiter = stop_database.registry(store, owner_lease_seconds=_LEASE)

    ticket = await waiter.request_turn(agent_id, turn_id)
    disposition = await waiter.wait_for_stop(ticket, timeout_seconds=0.3)

    assert disposition is StopDisposition.UNREACHABLE
    assert await _row_owner(database, generation_id, "stop_unresolved_invocations") == owner_id
    assert await _row_owner(database, generation_id, "stop_active_invocations") is None
    assert await store.lease.read(owner_id) is None


async def _main_renewal(database, owner_id: str, *, between=None) -> None:
    """Main's renewal of one owner's rows, before #4280 (`e578cc9fe`).

    ``_poll_owner_transaction``: inside one write transaction, the owner's
    rows locked, one reading of the database clock, written through
    ``database_timestamp_text`` to every live row of the owner's.
    ``between``, when given, is awaited once the rows are locked and before
    the clock is read, as a renewal held up there would be.
    """

    async with database.transaction(immediate=True):
        lock_clause = (
            " FOR UPDATE" if database_backend_type(database) == "postgres" else ""
        )
        rows = await database.fetchall(
            "SELECT generation_id FROM stop_active_invocations "
            f"WHERE owner_id = ? ORDER BY generation_id{lock_clause}",
            (owner_id,),
        )
        if between is not None:
            await between()
        now_text = database_timestamp_text(database, await database_clock(database))
        live = tuple(str(row[0]) for row in rows)
        if live:
            placeholders = ", ".join("?" for _ in live)
            await database.execute(
                "UPDATE stop_active_invocations SET heartbeat_at = ? "
                f"WHERE owner_id = ? AND generation_id IN ({placeholders})",
                (now_text, owner_id, *live),
            )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s20_an_old_owner_that_keeps_renewing_is_never_retired_then_is_once_it_stops(
    stop_database,
):
    database, store = await stop_database.store()
    old_owner_database = await stop_database.open()
    suffix = _suffix()
    owner_id, generation_id = f"old-owner-{suffix}", f"old-generation-{suffix}"
    agent_id, turn_id = f"did:test:s20-{suffix}", f"turn-{suffix}"
    assert await store.register(
        generation_id=generation_id,
        agent_id=agent_id,
        turn_id=turn_id,
        owner_id=owner_id,
        request_generation=1,
    )
    renewing = True
    # When the last renewal began: its heartbeat_at, read from the database
    # clock inside it, is no earlier than this.
    last_began = time.monotonic()

    async def old_owner() -> None:
        nonlocal last_began
        while renewing:
            began = time.monotonic()
            await _main_renewal(old_owner_database, owner_id)
            last_began = began
            await asyncio.sleep(_POLL)

    renewer = asyncio.create_task(old_owner())
    try:
        waiter = stop_database.registry(store, owner_lease_seconds=_LEASE)
        ticket = await waiter.request_turn(agent_id, turn_id)
        disposition = await waiter.wait_for_stop(ticket, timeout_seconds=3 * _LEASE)

        assert disposition is StopDisposition.UNREACHABLE
        row = await database.fetchone(
            "SELECT owner_id, stop_requested FROM stop_active_invocations "
            "WHERE generation_id = ?",
            (generation_id,),
        )
        assert row is not None and str(row[0]) == owner_id and int(row[1]) == 1
        assert await store.lease.read(owner_id) is None
    finally:
        renewing = False
        await renewer
    while not await store.reap_expired((generation_id,), lease_seconds=_LEASE):
        assert time.monotonic() - last_began < _LEASE + _SLACK
        await asyncio.sleep(_POLL)
    # Not before its last renewal was a lease old (heartbeat text is to the
    # millisecond).
    assert time.monotonic() - last_began >= _LEASE - 0.01
    assert await _row_owner(database, generation_id, "stop_unresolved_invocations") == owner_id
    assert await store.lease.read(owner_id) is None


async def _main_reap(database, generation_id: str, *, lease_seconds: float) -> bool:
    """Main's expiry retirement of one generation, before #4280 (`e578cc9fe`).

    ``reap_expired`` reads the row past the cutoff, then
    ``_retire_expired_generation`` (`:1364-1381`, `:1388-1392`) retires it
    with these two statements, conditioned on the heartbeat it read.
    """

    cutoff_sql, cutoff_args = database_lease_cutoff_sql(database, float(lease_seconds))
    async with database.transaction(immediate=True):
        rows = await database.fetchall(
            "SELECT generation_id, agent_id, heartbeat_at "
            "FROM stop_active_invocations "
            "WHERE generation_id IN (?) "
            f"AND heartbeat_at <= {cutoff_sql} ORDER BY generation_id",
            (generation_id, *cutoff_args),
        )
        if not rows:
            return False
        observed_heartbeat = rows[0][2]
        if database_backend_type(database) == "postgres":
            await database.fetchall(
                "SELECT generation_id FROM stop_active_invocations "
                "WHERE generation_id = ? FOR UPDATE",
                (generation_id,),
            )
        now_sql = database_now_sql(database)
        changed = await database.execute(
            "INSERT INTO stop_unresolved_invocations ("
            "generation_id, agent_id, turn_digest, public_turn_digest, "
            "request_generation, owner_id, expired_at) "
            "SELECT generation_id, agent_id, turn_digest, "
            "public_turn_digest, request_generation, owner_id, "
            f"{now_sql} FROM stop_active_invocations "
            "WHERE generation_id = ? AND heartbeat_at = ? "
            f"AND heartbeat_at <= {cutoff_sql} "
            "AND NOT EXISTS (SELECT 1 FROM stop_unresolved_invocations "
            "WHERE generation_id = ?)",
            (
                generation_id,
                observed_heartbeat,
                *cutoff_args,
                generation_id,
            ),
        )
        if changed == 0:
            return False
        deleted = await database.execute(
            "DELETE FROM stop_active_invocations "
            "WHERE generation_id = ? AND heartbeat_at = ?",
            (generation_id, observed_heartbeat),
        )
        assert deleted == 1
        return True


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s21_an_old_reaper_retiring_a_live_generation_fences_the_owner_and_stops_the_turn(
    stop_database,
):
    """Pins the deployment note (C4): an instance before #4280 that retires
    a live generation of an owner after it, a lease after registration,
    makes that owner fence, and the named turn does stop."""

    database, _store, registry, agent, turn, generation_id = await _turning_owner(
        stop_database
    )
    old_reaper_database = await stop_database.open()
    try:
        started = time.monotonic()
        # ``_main_reap`` is True only when main's INSERT moved the row into
        # the unresolved ledger and its DELETE removed it from active, in one
        # transaction. That is the evidence of the move: the owner's renewal
        # sees it at once, and its completion settlement then deletes the
        # unresolved row, so a later read of that row races the owner.
        while not await _main_reap(
            old_reaper_database, generation_id, lease_seconds=_LEASE
        ):
            assert time.monotonic() - started < _LEASE + 2.0
            await asyncio.sleep(_POLL)

        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(turn, timeout=10)
        assert _fence_reason(registry).startswith(
            "durable generation was lost: the owner heartbeat's renewal found "
            "it removed"
        )
        # Nothing put the generation back.
        assert await _row_owner(database, generation_id, "stop_active_invocations") is None
    finally:
        await _finish(agent, turn)


# --------------------------------------------------------------------------
# S14, S15: the owner's basis is the start of an accepted renewal.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s14_a_slow_lease_statement_fences_one_lease_after_it_began(
    stop_database, monkeypatch
):
    """M1: the lease runs from a renewal's start. A statement that takes 0.75
    of a lease, then succeeds, with no later renewal, fences a lease after the
    renewal began: after its start's lease runs out, and before a lease from
    the statement's return would. The bounds are those two instants, not
    wall-clock slack on a loaded runner (#4326)."""

    # A long lease: the slow statement (0.75 of it) ends a quarter lease
    # before the previous renewal's lease runs out, which leaves the fold
    # room to move the basis on a loaded runner.
    lease_seconds = _PROMPT_LEASE
    _database, _store, registry = await stop_database.owner(lease=lease_seconds)
    agent = _ReplicaAgent(f"did:test:s14-{_suffix()}")
    await _admit(registry, agent)
    heartbeat = registry._heartbeat
    slow, slow_done, failing = threading.Event(), threading.Event(), threading.Event()
    # When the slow statement returned, on the heartbeat thread.
    returned: list[float] = []
    original = StopOwnerLeaseStore.renew

    async def slow_renew(lease, owner_id, phase=None):
        if slow.is_set() and threading.current_thread().name == THREAD_NAME:
            slow.clear()
            await asyncio.sleep(0.75 * lease_seconds)
            try:
                return await original(lease, owner_id, phase)
            finally:
                returned.append(time.monotonic())
                failing.set()
                slow_done.set()
        return await original(lease, owner_id, phase)

    async def failing_after(original_poll, store, owner_id, **kwargs):
        if failing.is_set():
            raise ConnectionError("no later renewal")
        return await original_poll(store, owner_id, **kwargs)

    monkeypatch.setattr(StopOwnerLeaseStore, "renew", slow_renew)
    _patch_heartbeat_renewal(monkeypatch, failing_after)
    slow.set()
    assert await asyncio.to_thread(slow_done.wait, 10), (
        "the slow lease statement never returned"
    )
    statement_returned = returned[0]
    # Every attempt after the slow one fails, so the newest accepted renewal
    # to finish after the statement returned is the slow renewal itself.
    await _wait_for(
        lambda: (renewal := heartbeat.latest_renewed()) is not None
        and renewal.finished >= statement_returned,
        cause=lambda: f"the slow renewal was never accepted: {heartbeat.latest()}",
    )
    slow_renewal = heartbeat.latest_renewed()
    # Its phase timings show the statement held it 0.75 of a lease.
    longest_phase, longest = max(slow_renewal.phases, key=lambda phase: phase[1])
    assert longest >= 0.75 * lease_seconds - 0.001, slow_renewal.phases

    fenced_at = await _wait_fence(registry)

    reason = _fence_reason(registry)
    assert reason.startswith("owner lease not renewed for "), reason
    # Not before a lease from the renewal's start: the slow renewal was folded
    # in, and nothing older fenced.
    assert fenced_at - slow_renewal.started >= lease_seconds, (
        f"fenced {fenced_at - slow_renewal.started:.3f} s after the slow "
        f"renewal began, before its lease ran out: {reason}"
    )
    # Before a lease from the statement's return: the lease ran from the
    # renewal's start, not from when its statement finished (M1).
    assert fenced_at < statement_returned + lease_seconds, (
        f"fenced {fenced_at - statement_returned:.3f} s after the slow "
        f"statement returned, a lease or more ({longest_phase} took "
        f"{longest:.3f} s): the lease ran from the renewal's finish: {reason}"
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s15_an_admission_during_a_paused_heartbeat_fences_a_lease_after_the_last_renewal(
    stop_database, monkeypatch
):
    """M5: a generation admitted half a lease into a pause is covered from
    the last accepted renewal's start, not from its admission."""

    lease = 1.0
    held = _HeldRenewals(monkeypatch)
    _database, _store, registry = await stop_database.owner(lease=lease)
    try:
        await held.hold(registry._owner_id)
        last = registry._heartbeat.latest_accepted(registry._owner_id)
        await asyncio.sleep(max(0.0, last.started + 0.5 * lease - time.monotonic()))
        agent = _ReplicaAgent(f"did:test:s15-{_suffix()}")
        admitted_at = time.monotonic()
        await _admit(registry, agent)

        fenced_at = await _wait_fence(registry)

        assert fenced_at - last.started >= lease - 0.02
        # A lease after admission would be at least 1.5 leases after it.
        assert fenced_at - last.started < lease + _SLACK
        assert fenced_at - admitted_at < 0.75 * lease
    finally:
        held.release.set()


# --------------------------------------------------------------------------
# S16, S17: the lease row is created once per identity, and a lease that is
# over is never renewed again.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s16a_a_lease_store_unavailable_from_boot_refuses_admission_after_a_lease(
    stop_database, monkeypatch
):
    async def unavailable(original, store, owner_id, **kwargs):
        raise ConnectionError("lease store unavailable")

    _patch_heartbeat_renewal(monkeypatch, unavailable)
    database, _store, registry = await stop_database.owner(start=False)
    registry.start()
    agent = _ReplicaAgent(f"did:test:s16a-{_suffix()}")
    asked_at = time.monotonic()

    with pytest.raises(InvocationSelfFencedError) as refused:
        await registry.register(agent, "turn", 1)

    assert time.monotonic() - asked_at >= _LEASE - 0.05
    assert time.monotonic() - asked_at < _LEASE + _SLACK + 0.2
    assert "has not renewed the owner lease since it started" in str(refused.value)
    assert await database.fetchone(
        "SELECT 1 FROM stop_active_invocations WHERE agent_id = ?",
        (agent.agent_id,),
    ) is None


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s16b_a_deleted_lease_row_is_missing_and_never_recreated(stop_database):
    _database, store, registry = await stop_database.owner()
    agent = _ReplicaAgent(f"did:test:s16b-{_suffix()}")
    await _admit(registry, agent)
    owner_id = registry._owner_id
    # Two observed renewals, so the fence can name the clocks' gaps (N2).
    await _wait_for(lambda: registry._clock_gaps is not None)

    await store.lease_db.execute(
        "DELETE FROM stop_owner_leases WHERE owner_id = ?", (owner_id,)
    )
    await _wait_fence(registry)
    await asyncio.sleep(25 * _POLL)

    assert _fence_reason(registry).startswith("owner lease row is missing")
    assert re.search(_DECLINED_GAPS + "$", _fence_reason(registry)), (
        _fence_reason(registry)
    )
    over = registry._heartbeat.lease_over(owner_id).over
    assert over.outcome == LEASE_MISSING and over.clock is not None
    assert await store.lease.read(owner_id) is None


class _HeartbeatKilled(BaseException):
    """Ends the heartbeat thread from inside a renewal, as a crash would."""


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s16c_a_restarted_thread_does_not_recreate_a_deleted_lease_row(
    stop_database, monkeypatch
):
    kill = threading.Event()

    async def killable(original, store, owner_id, **kwargs):
        if kill.is_set():
            kill.clear()
            raise _HeartbeatKilled()
        return await original(store, owner_id, **kwargs)

    _patch_heartbeat_renewal(monkeypatch, killable)
    _database, store, registry = await stop_database.owner()
    agent = _ReplicaAgent(f"did:test:s16c-{_suffix()}")
    await _admit(registry, agent)
    owner_id = registry._owner_id
    heartbeat = registry._heartbeat

    kill.set()
    await _wait_for(lambda: not heartbeat.alive)
    # Nothing restarted it: the next thread starts only after the delete.
    assert heartbeat.launches == 1
    assert await store.lease.read(owner_id) is not None
    await store.lease_db.execute(
        "DELETE FROM stop_owner_leases WHERE owner_id = ?", (owner_id,)
    )
    assert heartbeat.launches == 1 and not heartbeat.alive
    assert heartbeat.ensure_running()
    await _wait_fence(registry)
    await asyncio.sleep(25 * _POLL)

    assert heartbeat.launches == 2
    assert _fence_reason(registry).startswith("owner lease row is missing")
    assert heartbeat.lease_over(owner_id).over.outcome == LEASE_MISSING
    assert await store.lease.read(owner_id) is None


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s17_after_an_ended_identity_the_same_thread_renews_the_next_and_admits(
    stop_database,
):
    _database, store, registry = await stop_database.owner()
    heartbeat = registry._heartbeat
    ended_owner_id = registry._owner_id

    await store.lease_db.execute(
        "UPDATE stop_owner_leases SET ended_at = renewed_at WHERE owner_id = ?",
        (ended_owner_id,),
    )
    await _wait_fence(registry)
    await _wait_for(lambda: registry.owner_epoch == 2 and not registry._lease_lost)

    assert heartbeat.launches == 1 and heartbeat.alive
    assert registry._owner_id != ended_owner_id
    agent = _ReplicaAgent(f"did:test:s17-{_suffix()}")
    assert await registry.register(agent, "turn", 1)
    assert not (await store.lease.read(registry._owner_id)).ended
    # The admitted turn stays covered: the one fence is the ended identity's.
    await asyncio.sleep(_LEASE + _SLACK)
    assert len(registry.fences) == 1, _no_fence(registry)
    assert _fence_reason(registry).startswith("owner lease was declared ended")
    assert heartbeat.latest_renewed().owner_id == registry._owner_id


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_an_admission_re_establishes_an_idle_owner_once_then_refuses(
    stop_database, monkeypatch
):
    """rv-4280-4, choice 1: an admission whose owner fenced with nothing
    cancelled re-establishes ownership once, never twice.

    The heartbeat thread dies while the owner is idle, and the next admission
    restarts it more than a lease later, so the first identity has lapsed (M2).
    That fence cancelled nothing: the admission re-establishes ownership under
    a second identity. That identity's lease row is then lost (S16(b)), and
    the heartbeat finds it missing before the admission is vouched for. The
    second pass ends fenced too, so the admission is refused rather than
    re-establishing a third identity.
    """

    kill = threading.Event()
    established = threading.Event()
    accepted: set[str] = set()
    lost: set[str] = set()
    first_owner: list[str] = []

    async def renewal(original, store, owner_id, **kwargs):
        if kill.is_set():
            kill.clear()
            raise _HeartbeatKilled()
        if (
            first_owner
            and owner_id != first_owner[0]
            and owner_id in accepted
            and not lost
        ):
            # The re-established identity's row is lost before its next
            # renewal, once the admission has re-established it.
            assert await asyncio.to_thread(established.wait, 10)
            lost.add(owner_id)
            await store.lease_db.execute(
                "DELETE FROM stop_owner_leases WHERE owner_id = ?", (owner_id,)
            )
        outcome = await original(store, owner_id, **kwargs)
        if not isinstance(outcome, OwnerLeaseOver):
            accepted.add(owner_id)
        return outcome

    _patch_heartbeat_renewal(monkeypatch, renewal)
    database, _store, registry = await stop_database.owner()
    heartbeat = registry._heartbeat
    first_owner.append(registry._owner_id)
    second_owner: list[str] = []
    reacquire = registry._reacquire_owner_lease

    async def reacquiring() -> None:
        try:
            await reacquire()
            if second_owner or registry._lease_lost:
                return
            second_owner.append(registry._owner_id)
            established.set()
            # Hold this loop until the heartbeat publishes the new identity's
            # lease as over, so the admission's own check sees it, not the
            # relay's.
            deadline = time.monotonic() + 5
            while heartbeat.lease_over(registry._owner_id) is None:
                assert time.monotonic() < deadline
                time.sleep(0.005)
        finally:
            # Never leave the heartbeat thread parked on it.
            established.set()

    registry._reacquire_owner_lease = reacquiring

    kill.set()
    await _wait_for(lambda: not heartbeat.alive)
    await asyncio.sleep(_LEASE + 0.2)
    # Idle, so nothing fenced and nothing restarted it.
    assert not registry.fences
    assert heartbeat.launches == 1

    agent = _ReplicaAgent(f"did:test:bounded-reestablish-{_suffix()}")
    with pytest.raises(InvocationSelfFencedError) as refused:
        await registry.register(agent, "turn", 1)

    message = str(refused.value)
    assert message.startswith(
        "distributed Stop owner lease expired before admission (epoch 2: "
        "owner lease row is missing"
    ), message
    assert heartbeat.launches == 2
    assert second_owner and second_owner[0] != first_owner[0]
    assert heartbeat.lease_over(first_owner[0]).over.outcome == LEASE_LAPSED
    assert heartbeat.lease_over(second_owner[0]).over.outcome == LEASE_MISSING
    lapse, missing = (reason for _, reason in registry.fences[:2])
    assert lapse.startswith("owner lease not renewed for "), lapse
    assert "began a lease or more after its last accepted renewal" in lapse
    assert missing.startswith("owner lease row is missing"), missing
    assert await database.fetchone(
        "SELECT 1 FROM stop_active_invocations WHERE agent_id = ?",
        (agent.agent_id,),
    ) is None


# --------------------------------------------------------------------------
# S18, S19: the move is conditioned on the owner, and the declaration never
# waits for the host database.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s18_an_ended_owner_cannot_move_another_owners_generation(stop_database):
    database, store = await stop_database.store()
    ended_owner, _ = await _lease_owner_with_generation(store, stale=True)
    await store.lease_db.execute(
        "UPDATE stop_owner_leases SET ended_at = renewed_at WHERE owner_id = ?",
        (ended_owner,),
    )
    other_owner, generation_id = await _lease_owner_with_generation(store, stale=False)

    async with database.transaction(immediate=True):
        assert await store._retire_generation(generation_id, ended_owner) is False

    assert await _row_owner(database, generation_id, "stop_active_invocations") == other_owner
    assert await _row_owner(database, generation_id, "stop_unresolved_invocations") is None


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s19_a_declaration_commits_while_the_host_writer_slot_is_held(
    sqlite_stop_database,
):
    database, store = await sqlite_stop_database.store()
    owner_id, generation_id = await _lease_owner_with_generation(store, stale=True)
    _peer_database, peer = await sqlite_stop_database.store()
    # An observer of the lease file, closed with the other connections.
    observer = await sqlite_stop_database.open_file(
        stop_owner_lease_database_path(sqlite_stop_database.path)
    )
    holder = sqlite3.connect(
        str(sqlite_stop_database.path),
        isolation_level=None,
        timeout=5,
        check_same_thread=False,
    )
    reap = None
    reaped = None
    try:
        holder.execute("BEGIN IMMEDIATE")
        reap = asyncio.create_task(
            peer.reap_expired((generation_id,), lease_seconds=_LEASE)
        )

        async def declared() -> bool:
            row = await observer.fetchone(
                "SELECT ended_at FROM stop_owner_leases WHERE owner_id = ?",
                (owner_id,),
            )
            return row is not None and row[0] is not None

        deadline = time.monotonic() + 10
        while not await declared():
            assert time.monotonic() < deadline, "declared only after the hold"
            await asyncio.sleep(_POLL)
        assert holder.in_transaction
        assert not reap.done()
    finally:
        try:
            holder.rollback()
        finally:
            holder.close()
        if reap is not None:
            reaped = await asyncio.wait_for(reap, timeout=10)
    assert reaped == (generation_id,)
    assert await _row_owner(database, generation_id, "stop_unresolved_invocations") == owner_id


# --------------------------------------------------------------------------
# N1: the binding's re-read judges presence, never heartbeat_at (#4081, C11).
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_n1_a_turn_admitted_more_than_a_lease_ago_binds_on_a_healthy_owner(
    stop_database,
):
    """``heartbeat_at`` is written once, at registration (L5), so every turn
    older than a lease has an old one. The binding's re-read of the row
    (``read_owner`` through ``_confirm_generation``) judges the row present
    or absent, as the renewal's inventory does: a turn bound more than a
    lease after its admission, under an owner that renews, binds and nothing
    fences. Replaces ``test_a_confirm_read_leaves_an_expired_row_to_the_heartbeat``.
    """

    database, _store, registry = await stop_database.owner()
    agent = _ReplicaAgent(f"did:test:n1-{_suffix()}")
    generation_id = await _admit(registry, agent, "private-request")
    registered = await database.fetchone(
        "SELECT heartbeat_at FROM stop_active_invocations WHERE generation_id = ?",
        (generation_id,),
    )

    await asyncio.sleep(2 * _LEASE)
    assert not registry.fences, _no_fence(registry)

    assert await registry.bind_public_turn(agent, "public-turn", "private-request", 1)
    row = await database.fetchone(
        "SELECT heartbeat_at, public_turn_digest, owner_id "
        "FROM stop_active_invocations WHERE generation_id = ?",
        (generation_id,),
    )
    # Still the registration's heartbeat, a lease and more old, and bound.
    assert row[0] == registered[0]
    assert row[1] is not None and str(row[2]) == registry._owner_id
    assert not registry.fences, _no_fence(registry)


# --------------------------------------------------------------------------
# N2: what no other test pinned.
# --------------------------------------------------------------------------


async def _locking_read_waits(database) -> int:
    """PostgreSQL sessions on this database waiting for a lock, now, in a
    locking read (``SELECT ... FOR UPDATE``) of ``stop_active_invocations``.

    Only a statement that is waiting counts. A session that holds the lock
    and is idle in its transaction is not waiting for one.
    """

    return int(
        await database.fetchval(
            "SELECT count(*) FROM pg_stat_activity "
            "WHERE datname = current_database() AND wait_event_type = 'Lock' "
            "AND query ILIKE 'SELECT %stop_active_invocations%FOR UPDATE%'"
        )
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_n2_a_lease_less_reap_waits_for_an_old_owners_renewal_and_moves_nothing(
    stop_database,
):
    """M4a: an old owner's renewal holds its row (PostgreSQL: ``FOR UPDATE``;
    SQLite: the writer slot) while a Stop's reap of that lease-less
    generation runs. The reap waits for it, then judges the ``heartbeat_at``
    that renewal wrote, and moves nothing. On PostgreSQL that is the row lock
    L3 takes before it reads ``heartbeat_at``: the reap waits in that locking
    read. Without it the reap reads ``heartbeat_at`` unlocked, and the
    statement left waiting for the renewal is its ``DELETE``, which then
    finds the row changed and raises."""

    database, store = await stop_database.store()
    old_owner_database = await stop_database.open()
    suffix = _suffix()
    owner_id, generation_id = f"old-owner-{suffix}", f"old-generation-{suffix}"
    assert await store.register(
        generation_id=generation_id,
        agent_id=f"did:test:n2b-{suffix}",
        turn_id=f"turn-{suffix}",
        owner_id=owner_id,
        request_generation=1,
    )
    lease_old = await database_clock(database) - timedelta(seconds=_LEASE + 0.2)
    await database.execute(
        "UPDATE stop_active_invocations SET heartbeat_at = ? WHERE generation_id = ?",
        (database_timestamp_text(database, lease_old), generation_id),
    )
    locked, release = asyncio.Event(), asyncio.Event()

    async def held() -> None:
        locked.set()
        await asyncio.wait_for(release.wait(), timeout=10)

    renewal = asyncio.create_task(
        _main_renewal(old_owner_database, owner_id, between=held)
    )
    reap = None
    try:
        await asyncio.wait_for(locked.wait(), timeout=10)
        waits_before = (
            await _locking_read_waits(database)
            if stop_database.backend == "postgres"
            else 0
        )
        reap = asyncio.create_task(
            store.reap_expired((generation_id,), lease_seconds=_LEASE)
        )
        if stop_database.backend == "postgres":
            deadline = time.monotonic() + 10
            while await _locking_read_waits(database) <= waits_before:
                assert time.monotonic() < deadline, (
                    "the reap never waited in its locking read"
                )
                assert not reap.done(), reap
                await asyncio.sleep(_POLL)
        else:
            await asyncio.sleep(10 * _POLL)
        assert not reap.done()
        release.set()
        await asyncio.wait_for(renewal, timeout=10)

        assert await asyncio.wait_for(reap, timeout=10) == ()
    finally:
        release.set()
        await asyncio.gather(renewal, return_exceptions=True)
        if reap is not None:
            await asyncio.gather(reap, return_exceptions=True)
    assert await _row_owner(database, generation_id, "stop_active_invocations") == owner_id
    assert await _row_owner(database, generation_id, "stop_unresolved_invocations") is None
    assert await store.lease.read(owner_id) is None


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.parametrize("outcome", [LEASE_ENDED, LEASE_MISSING, LEASE_LAPSED])
async def test_n2_an_attempt_that_finds_the_lease_over_is_never_a_renewal(outcome):
    """``lapsed``, ``ended`` and ``missing`` set neither the heartbeat's newest
    renewal nor the identity's newest accepted one (au-4280-2, condition 1):
    the registry folds only renewals, and M2 measures from the accepted one."""

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def no_database():
        yield None

    over_now = threading.Event()

    async def renew(_databases, owner_id):
        if over_now.is_set():
            if outcome == LEASE_LAPSED:
                # Nothing is accepted until the identity lapses (M2).
                raise ConnectionError("renewal store unavailable")
            return OwnerLeaseOver(outcome, f"owner lease {outcome}")
        return ("inventory", owner_id)

    heartbeat = OwnerHeartbeat(
        no_database, renew, interval_seconds=_POLL, lease_seconds=_LEASE
    )
    heartbeat.start("over-owner")
    try:
        await _wait_for(lambda: heartbeat.latest_accepted("over-owner") is not None)
        over_now.set()
        await _wait_for(lambda: heartbeat.lease_over("over-owner") is not None)
        over = heartbeat.lease_over("over-owner")
        accepted = heartbeat.latest_accepted("over-owner")

        assert over.over.outcome == outcome
        assert not over.accepted
        assert accepted.started < over.started
        assert heartbeat.latest_renewed() is accepted
        # And it stays so: nothing later renews that identity.
        await asyncio.sleep(5 * _POLL)
        assert heartbeat.latest_renewed() is accepted
        assert heartbeat.latest_accepted("over-owner") is accepted
    finally:
        assert await heartbeat.stop(timeout=10)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_n2_an_admission_waiting_for_a_restarted_heartbeat_leaves_on_its_lapse(
    stop_database, monkeypatch
):
    """au-4280-2: the admission's wait for a restarted heartbeat leaves as
    soon as that heartbeat publishes the identity lapsed (M2), rather than
    holding the registration lock until the restart's deadline a lease
    later. With the relay stopped, only the admission's own loop can see the
    lapse; it re-establishes the idle owner and admits."""

    kill = threading.Event()
    publish_gate = _PublishOverGate(monkeypatch)

    async def killable(original, store, owner_id, **kwargs):
        if kill.is_set():
            kill.clear()
            raise _HeartbeatKilled()
        return await original(store, owner_id, **kwargs)

    _patch_heartbeat_renewal(monkeypatch, killable)
    _database, _store, registry = await stop_database.owner()
    heartbeat = registry._heartbeat
    lapsing_owner_id = registry._owner_id
    await _stop_relay(registry)
    admission = None
    try:
        kill.set()
        await _wait_for(lambda: not heartbeat.alive)
        # More than a lease since the identity's last accepted renewal.
        await asyncio.sleep(_LEASE + 0.1)
        publish_gate.hold()
        agent = _ReplicaAgent(f"did:test:n2d-{_suffix()}")
        admission = asyncio.create_task(registry.register(agent, "turn", 1))
        # The restarted thread found the lapse and is about to publish it.
        assert await asyncio.to_thread(publish_gate.parked.wait, 10)
        await asyncio.sleep(5 * _POLL)
        assert not admission.done() and not registry.fences
        released_at = time.monotonic()
        publish_gate.open()

        assert await asyncio.wait_for(admission, timeout=10)
        assert time.monotonic() - released_at < _LEASE / 2
        assert heartbeat.launches == 2
        assert heartbeat.lease_over(lapsing_owner_id).over.outcome == LEASE_LAPSED
        assert registry.owner_epoch == 2 and registry._owner_id != lapsing_owner_id
        assert len(registry.fences) == 1
        assert "began a lease or more after its last accepted renewal" in (
            _fence_reason(registry)
        )
    finally:
        publish_gate.release()
        if admission is not None:
            await asyncio.gather(admission, return_exceptions=True)


# --------------------------------------------------------------------------
# rv-4280-8: a never-started registry (P3-4) and the store opener (X2).
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_p3_4_a_registry_that_was_never_started_refuses_admission_by_name(
    stop_database,
):
    """Nothing renews the owner lease of a registry that was never started,
    so no admission can be vouched for (#4280, L1a): it is refused, naming
    why, and writes no active row (rv-4280-8, P3-4)."""

    database, _store, registry = await stop_database.owner(start=False)
    agent = _ReplicaAgent(f"did:test:p34-{_suffix()}")

    with pytest.raises(InvocationSelfFencedError) as refused:
        await registry.register(agent, "turn", 1)
    assert str(refused.value) == (
        "distributed Stop owner heartbeat was never started, so admission was "
        "refused: nothing renews the owner lease"
    )
    assert registry._heartbeat is None
    assert registry._active == {}
    assert not registry.fences and not registry._lease_lost
    rows = await database.fetchall(
        "SELECT generation_id FROM stop_active_invocations WHERE agent_id = ?",
        (agent.agent_id,),
    )
    assert rows == []


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_x2_the_opener_a_sqlite_store_names_is_exported_by_the_stop_package(
    sqlite_stop_database,
):
    """A SQLite store built without its lease database tells its caller to
    open the store with ``open_distributed_invocation_store``. That name is
    exported by ``kestrel_sovereign.stop``, and opens a store whose lease is
    in its own file (rv-4280-8, X2)."""

    from kestrel_sovereign import stop

    database = await sqlite_stop_database.open()
    with pytest.raises(RuntimeError) as named:
        DistributedInvocationStore(database).lease_db
    message = str(named.value)
    assert message.endswith("open the store with open_distributed_invocation_store")
    opener_name = message.rsplit(" ", 1)[-1]
    assert opener_name in stop.__all__
    opener = getattr(stop, opener_name)
    assert opener is invocation_module.open_distributed_invocation_store

    store = await opener(database)
    sqlite_stop_database._stores.append(store)
    await store.ensure_schema()
    assert store.lease_db is not database
    assert await store.lease.read("no-such-owner") is None


# --------------------------------------------------------------------------
# #4300: what a fence reason says about why. Every owner below still fences;
# only what the reason names changes.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    "found", ["ended", "missing", "read_back_failed", "clock_read_failed"]
)
async def test_4300_a_declined_renewal_reads_the_clock_once_after_its_read_back(
    stop_database, monkeypatch, found
):
    """M3 as #4300 changes it: a renewal that changed no row is followed by
    one read-back and, when that read-back found the row ended or missing,
    one read of the lease store's clock, in that order, and no other read of
    either. A failed read-back takes no clock reading and says so; so does a
    reading that failed. The reading is carried on the outcome for the
    fence."""

    _database, store = await stop_database.store()
    owner_id, _generation_id = await _lease_owner_with_generation(store, stale=False)
    if found == "missing":
        await store.lease_db.execute(
            "DELETE FROM stop_owner_leases WHERE owner_id = ?", (owner_id,)
        )
    else:
        await store.lease_db.execute(
            "UPDATE stop_owner_leases SET ended_at = renewed_at WHERE owner_id = ?",
            (owner_id,),
        )
    calls: list[str] = []
    read = StopOwnerLeaseStore.read
    read_clock = invocation_module.database_clock

    async def read_back(lease, owner):
        calls.append("read-back")
        if found == "read_back_failed":
            raise ConnectionError("read-back unavailable")
        return await read(lease, owner)

    async def clock(database):
        calls.append("clock")
        if found == "clock_read_failed":
            raise ConnectionError("clock unavailable")
        return await read_clock(database)

    monkeypatch.setattr(StopOwnerLeaseStore, "read", read_back)
    before = await read_clock(store.lease_db)
    monkeypatch.setattr(invocation_module, "database_clock", clock)

    over = await store.poll_owner(owner_id, insert=False)

    assert isinstance(over, OwnerLeaseOver)
    if found == "read_back_failed":
        assert calls == ["read-back"]
        assert over.reason == (
            "owner lease was declared ended: its renewal changed no row and the "
            "read-back failed (ConnectionError), so it took no clock reading"
        )
        assert over.outcome == LEASE_ENDED and over.clock is None
        return
    assert calls == ["read-back", "clock"]
    declared = (
        "owner lease row is missing: its renewal changed no row and found no "
        "lease row"
        if found == "missing"
        else "owner lease was declared ended: its renewal changed no row and the "
        "lease row has ended_at set"
    )
    assert over.outcome == (LEASE_MISSING if found == "missing" else LEASE_ENDED)
    if found == "clock_read_failed":
        assert over.clock is None
        assert over.reason == (
            f"{declared}; its clock read failed (ConnectionError), so it took no "
            "clock reading"
        )
        return
    assert over.reason == declared
    assert over.clock is not None
    # Read on the lease store's clock during the attempt.
    after = await read_clock(store.lease_db)
    assert before <= over.clock.database_now <= after


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_4300_a_declared_ended_fence_whose_read_back_failed_says_no_clock_reading(
    stop_database, monkeypatch
):
    """A Stop declares the owner ended and the owner's read-back of its
    declined renewal fails: the fence says it took no clock reading, and the
    gaps it names are labelled as the last two observed renewals', never as
    reaching the renewal that changed no row (#4300)."""

    failing = threading.Event()
    read = StopOwnerLeaseStore.read

    async def read_back(lease, owner):
        # Only the heartbeat's declined renewal reads a lease row on its
        # thread; the test's own reads run on the test's thread.
        if failing.is_set() and threading.current_thread().name == THREAD_NAME:
            raise ConnectionError("read-back unavailable")
        return await read(lease, owner)

    monkeypatch.setattr(StopOwnerLeaseStore, "read", read_back)
    _database, store, registry, agent, turn, _generation_id = await _turning_owner(
        stop_database, lease=_PROMPT_LEASE
    )
    owner_id = registry._owner_id
    try:
        # Set first, so the first renewal declined is the one that fails.
        failing.set()
        await store.lease_db.execute(
            "UPDATE stop_owner_leases SET ended_at = renewed_at WHERE owner_id = ?",
            (owner_id,),
        )
        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(turn, timeout=10)

        reason = _fence_reason(registry)
        assert re.fullmatch(
            re.escape(
                "owner lease was declared ended: its renewal changed no row and "
                "the read-back failed (ConnectionError), so it took no clock "
                "reading; "
            )
            + _GAPS
            + "(: clock discontinuity)?",
            reason,
        ), reason
        over = registry._heartbeat.lease_over(owner_id).over
        assert over.outcome == LEASE_ENDED and over.clock is None
    finally:
        failing.clear()
        await _finish(agent, turn)


def _lapsing_heartbeat(renew, *, interval: float, lease: float) -> OwnerHeartbeat:
    """A heartbeat over ``renew``, with no database, on ``lease``."""

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def no_database():
        yield None

    return OwnerHeartbeat(
        no_database, renew, interval_seconds=interval, lease_seconds=lease
    )


def _describe_calls_on_the_heartbeat_thread(monkeypatch) -> list[float]:
    """Record every ``describe()`` the heartbeat thread itself makes.

    The lapse reason must not come from it (#4300): ``_launch`` assigns the
    new thread only after ``thread.start()``, so a restarted thread's first
    attempt could still read the previous, exited thread there.
    """

    calls: list[float] = []
    describe = OwnerHeartbeat.describe

    def recording(heartbeat, now, lease_seconds):
        if threading.current_thread().name == THREAD_NAME:
            calls.append(now)
        return describe(heartbeat, now, lease_seconds)

    monkeypatch.setattr(OwnerHeartbeat, "describe", recording)
    return calls


_M2_LAPSE = (
    "owner lease not renewed for {lapsed:.1f} s (lease is {lease:.1f} s): the "
    "heartbeat's next attempt began a lease or more after its last accepted "
    "renewal, so it renewed nothing; "
)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_4300_a_lapse_names_a_slow_last_accepted_renewal_and_its_phase(
    monkeypatch,
):
    """An idle owner's last accepted renewal takes more than a lease, most of
    it in ``write``; the next attempt finds the identity lapsed (M2). The
    lapse names that renewal as slow, with the phase it spent longest in,
    read from the record the heartbeat keeps of it (#4300). Before #4300 the
    phases were only in a separate slow-renewal warning."""

    describes = _describe_calls_on_the_heartbeat_thread(monkeypatch)
    slow = threading.Event()
    slow.set()
    heartbeat: OwnerHeartbeat | None = None

    async def renew(_databases, owner_id):
        if slow.is_set():
            slow.clear()
            heartbeat.enter_phase(PHASE_WRITE)
            await asyncio.sleep(_LEASE + 0.1)
        return ("inventory", owner_id)

    heartbeat = _lapsing_heartbeat(renew, interval=_POLL, lease=_LEASE)
    heartbeat.start("slow-owner")
    try:
        await _wait_for(lambda: heartbeat.lease_over("slow-owner") is not None)
        lapse = heartbeat.lease_over("slow-owner")
        accepted = heartbeat.latest_accepted("slow-owner")

        took = accepted.finished - accepted.started
        assert took >= _LEASE
        phase, spent = max(accepted.phases, key=lambda entry: entry[1])
        assert phase == PHASE_WRITE
        assert lapse.over.outcome == LEASE_LAPSED
        assert lapse.over.reason == _M2_LAPSE.format(
            lapsed=lapse.started - accepted.started, lease=_LEASE
        ) + (
            f"its last accepted renewal took {took:.1f} s, {spent:.1f} s of it "
            "in write, so the lease ran out inside it"
        )
        assert describes == []
    finally:
        assert await heartbeat.stop(timeout=10)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_4300_a_lapse_after_an_on_time_renewal_names_the_gap_after_it(
    monkeypatch,
):
    """The last accepted renewal finishes at once, and the heartbeat's next
    attempt begins more than a lease later (its interval here is longer than
    the lease, as a paused thread's would be). The lapse says that renewal
    finished on time and the gap came after it, naming the gap (#4300)."""

    describes = _describe_calls_on_the_heartbeat_thread(monkeypatch)
    # Long enough that a renewal doing nothing never takes a quarter of it,
    # which would add its longest phase to the reason.
    lease = _PROMPT_LEASE

    async def renew(_databases, owner_id):
        return ("inventory", owner_id)

    heartbeat = _lapsing_heartbeat(renew, interval=lease + 0.1, lease=lease)
    heartbeat.start("paused-owner")
    try:
        await _wait_for(lambda: heartbeat.lease_over("paused-owner") is not None)
        lapse = heartbeat.lease_over("paused-owner")
        accepted = heartbeat.latest_accepted("paused-owner")

        took = accepted.finished - accepted.started
        gap = lapse.started - accepted.finished
        assert took < lease / 4
        assert gap >= lease - took
        assert lapse.over.outcome == LEASE_LAPSED
        assert lapse.over.reason == _M2_LAPSE.format(
            lapsed=lapse.started - accepted.started, lease=lease
        ) + (
            f"its last accepted renewal finished on time, taking {took:.1f} s, "
            f"and the gap came after it: the next attempt began {gap:.1f} s "
            "after it finished"
        )
        assert describes == []
    finally:
        assert await heartbeat.stop(timeout=10)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_4300_a_generation_removed_under_a_healthy_owner_fences_as_lost(
    stop_database,
):
    """A generation's row is removed while the heartbeat renews on time and
    nothing on the loop observes it for more than a lease, as a blocked loop
    would (S12's setup). The removed generation keeps the basis it had, a
    lease old by then, but the owner's heartbeat had just renewed: the fence
    names the generation lost, not a lapse whose own reason says the last
    renewal finished a moment ago (#4300). A row removed by anything else,
    such as a reaper from before #4280, fences the same way."""

    # A lease long enough that the heartbeat, renewing every poll, stays
    # well inside it on a loaded runner.
    lease = _PROMPT_LEASE
    database, _store, registry, agent, turn, generation_id = await _turning_owner(
        stop_database, lease=lease
    )
    heartbeat = registry._heartbeat
    owner_id = registry._owner_id
    try:
        # From here only this test's own call observes the heartbeat.
        await _stop_relay(registry)
        basis = registry._renewed_at[generation_id]
        await database.execute(
            "DELETE FROM stop_active_invocations WHERE generation_id = ?",
            (generation_id,),
        )
        removed_at = time.monotonic()
        await _wait_for(
            lambda: time.monotonic() - basis >= lease + _POLL
            and heartbeat.latest_accepted(owner_id).started > removed_at
        )
        last = heartbeat.latest_accepted(owner_id)
        # A healthy owner: renewed within the lease, its lease not over, and
        # its newest inventory without the removed row.
        assert generation_id not in last.poll.live_generation_ids
        assert time.monotonic() - last.started < lease
        assert heartbeat.lease_over(owner_id) is None
        assert registry.fences == [], _no_fence(registry)

        registry._observe_owner_heartbeat()

        assert len(registry.fences) == 1, registry.fences
        reason = _fence_reason(registry)
        assert reason.startswith(
            "durable generation was lost: the owner heartbeat's renewal found "
            "it removed; "
        ), reason
        assert re.search(_GAPS + "(: clock discontinuity)?$", reason), reason
        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(turn, timeout=10)
    finally:
        await _finish(agent, turn)


# --------------------------------------------------------------------------
# #4300, from Nellie's review ar-4336-1 (P2-1 to P2-3). Diagnostics only:
# what an attempt and a fence say, never whether the owner fences.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.parametrize("raised_by", ["clock_read", "read_back"])
async def test_4300_control_raised_after_a_declined_renewal_is_terminal_control(
    stop_database, monkeypatch, raised_by
):
    """A renewal that changed no row reads its row back, and the read-back,
    or the clock read after it, raises execution control (P2-1). That is
    control, as from the lease statement (#3889), never a clock read or
    read-back that failed: the identity's lease is not published as over.
    The heartbeat keeps the exception on the attempt and renews nothing more,
    for that identity or the next, so ownership is not re-established; the
    registry retains it as terminal control and fences on it, and both the
    fence reason and the heartbeat's own state name it."""

    raised: list[BaseException] = []
    read_back = threading.Event()
    read = StopOwnerLeaseStore.read
    read_clock = invocation_module.database_clock

    def raise_control_once():
        if not raised:
            raised.append(ExecutionCommitOutcomeError("unknown"))
            raise raised[-1]

    async def reading_back(lease, owner):
        # Only a declined renewal reads a lease row on the heartbeat's thread.
        if threading.current_thread().name == THREAD_NAME:
            read_back.set()
            if raised_by == "read_back":
                raise_control_once()
        return await read(lease, owner)

    async def clock(database):
        if (
            raised_by == "clock_read"
            and read_back.is_set()
            and threading.current_thread().name == THREAD_NAME
        ):
            raise_control_once()
        return await read_clock(database)

    attempts: list[str] = []

    async def counting(original, store, owner_id, **kwargs):
        attempts.append(owner_id)
        return await original(store, owner_id, **kwargs)

    monkeypatch.setattr(StopOwnerLeaseStore, "read", reading_back)
    monkeypatch.setattr(invocation_module, "database_clock", clock)
    _patch_heartbeat_renewal(monkeypatch, counting)
    # Not the fixture's registry: this one's close raises the control, which
    # the test asserts, so the fixture must not close it again.
    _database, store = await stop_database.store()
    registry = DistributedInvocationRegistry(
        store, poll_seconds=_POLL, owner_lease_seconds=_PROMPT_LEASE
    )
    _record_fences(registry)
    registry.start()
    heartbeat = registry._heartbeat
    owner_id = registry._owner_id
    closed = False
    try:
        await _wait_for(lambda: heartbeat.latest_accepted(owner_id) is not None)
        await store.lease_db.execute(
            "UPDATE stop_owner_leases SET ended_at = renewed_at WHERE owner_id = ?",
            (owner_id,),
        )
        await _wait_for(lambda: registry._lease_lost)

        (control,) = raised
        latest = heartbeat.latest()
        assert latest.owner_id == owner_id
        assert latest.control is control
        assert latest.failure == "ExecutionCommitOutcomeError"
        # Never published as over: it is not an ended lease whose clock read
        # or read-back failed.
        assert latest.over is None and heartbeat.lease_over(owner_id) is None
        assert registry._terminal_control is control
        assert registry.owner_lifecycle_status == "self_fenced"
        assert len(registry.fences) == 1, registry.fences
        assert _fence_reason(registry).startswith(
            "original execution control retained by Stop settlement; "
        ), _fence_reason(registry)
        assert registry.owner_fence_reason.startswith(
            "epoch 1: original execution control retained by Stop settlement; "
        ), registry.owner_fence_reason
        assert heartbeat.describe(time.monotonic(), _PROMPT_LEASE) == (
            "its last renewal raised execution control "
            "(ExecutionCommitOutcomeError), which is never retried"
        )

        # The heartbeat halts: no attempt for that identity or the candidate
        # it was pointed at, so ownership is not re-established.
        made = len(attempts)
        await asyncio.sleep(25 * _POLL)
        assert len(attempts) == made
        assert heartbeat.latest() is latest
        assert heartbeat.latest_accepted(registry._candidate_owner_id) is None
        assert registry._owner_id == owner_id and registry._lease_lost

        later = _ReplicaAgent(f"did:test:later-{_suffix()}")
        with pytest.raises(ExecutionCommitOutcomeError) as refused:
            await registry.register(later, "later-turn", 1)
        assert refused.value is control

        closed = True
        with pytest.raises(ExecutionCommitOutcomeError) as at_close:
            await registry.close()
        assert at_close.value is control
        assert not heartbeat.alive
    finally:
        if not closed:
            try:
                await registry.close()
            except ExecutionCommitOutcomeError:
                pass


class _ClockReadGate(_HeartbeatThreadGate):
    """Hold the owner heartbeat's next read of the lease store's clock.

    Once :meth:`arm` is called, the next clock read on the heartbeat's thread
    waits at the gate, inside the renewal's ``clock`` phase, until the test
    opens it. With ``after_read_back`` only a read that follows a read-back
    is held: the clock read of a renewal that changed no row.
    """

    def __init__(self, monkeypatch, *, after_read_back: bool):
        super().__init__("clock gate", "the renewal's clock read")
        self._armed = threading.Event()
        self._read_back = threading.Event()
        read = StopOwnerLeaseStore.read
        read_clock = invocation_module.database_clock

        async def reading_back(lease, owner):
            if threading.current_thread().name == THREAD_NAME:
                self._read_back.set()
            return await read(lease, owner)

        async def clock(database):
            if (
                threading.current_thread().name == THREAD_NAME
                and self._armed.is_set()
                and (self._read_back.is_set() or not after_read_back)
            ):
                self._armed.clear()
                self.wait_if_held()
            return await read_clock(database)

        monkeypatch.setattr(StopOwnerLeaseStore, "read", reading_back)
        monkeypatch.setattr(invocation_module, "database_clock", clock)

    def arm(self) -> None:
        self.hold()
        self._armed.set()


# What ``describe()`` says of an attempt held in its clock read.
_IN_CLOCK = (
    r"its renewal has been in flight for [0-9.]+ s, ([0-9.]+) s of it in "
    + PHASE_CLOCK
)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.parametrize("renewal", ["declined", "accepted"])
async def test_4300_a_held_clock_read_is_named_in_its_own_phase(
    stop_database, monkeypatch, caplog, renewal
):
    """A renewal's clock read hangs past the lease with a generation in
    flight (P2-2). The attempt is named as in ``clock``, not in the
    ``commit`` before it: by ``describe()``, in the lapse fence's reason, and,
    once it finishes, in the slow-renewal warning's phases. ``declined`` is
    the read a renewal that changed no row takes after its read-back (#4300);
    ``accepted`` is the read after the statement (#4280, M1), the same read
    on the same connection. Before this fix both were counted in
    ``commit``."""

    caplog.set_level(logging.WARNING, logger="kestrel_sovereign.stop.owner_heartbeat")
    declined = renewal == "declined"
    gate = _ClockReadGate(monkeypatch, after_read_back=declined)
    _database, store, registry, agent, turn, _generation_id = await _turning_owner(
        stop_database
    )
    heartbeat = registry._heartbeat
    owner_id = registry._owner_id
    try:
        # From here only this test's own call observes, so the lapse is
        # judged once the attempt is in its clock read: a relay could judge
        # it first, while a loaded runner held the attempt in ``commit``.
        await _stop_relay(registry)
        gate.arm()
        if declined:
            await store.lease_db.execute(
                "UPDATE stop_owner_leases SET ended_at = renewed_at "
                "WHERE owner_id = ?",
                (owner_id,),
            )
        assert await asyncio.to_thread(gate.parked.wait, 10), (
            "no clock read reached the clock gate within 10 s"
        )
        # The held attempt has not finished: the newest accepted renewal is
        # the one before it, and the generation's lease runs from it at the
        # latest (its basis is an accepted renewal's start, #4280 M5).
        last = heartbeat.latest_accepted(owner_id)
        assert registry._oldest_lease_renewal() <= last.started
        await _wait_for(lambda: time.monotonic() - last.started >= _LEASE + _POLL)
        assert registry.fences == [], _no_fence(registry)

        # The registry fences on the lapse, naming the clock read.
        registry._observe_owner_heartbeat()
        assert len(registry.fences) == 1, registry.fences
        reason = _fence_reason(registry)
        assert re.match(
            r"owner lease not renewed for [0-9.]+ s \(lease is [0-9.]+ s\): "
            + _IN_CLOCK
            + "; ",
            reason,
        ), reason
        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(turn, timeout=10)

        # Held a lease and more, it is still named as in clock.
        await asyncio.sleep(_LEASE + _SLACK)
        described = heartbeat.describe(time.monotonic(), _LEASE)
        in_clock = re.fullmatch(_IN_CLOCK, described)
        assert in_clock is not None, described
        assert float(in_clock.group(1)) >= _LEASE, described
        gate.open()

        # Once it finishes, its warning puts that time in clock, after
        # commit: before the inventory, or last for a declined renewal. A
        # declined renewal is named as such, never as renewed (#4337).
        phases = re.compile(
            r"\) and "
            + (
                r"declined: it found the lease ended, so it renewed nothing"
                if declined
                else "renewed"
            )
            + r"\. Its phases: (?:slot_wait|open) [0-9.]+ s, write [0-9.]+ s, "
            r"commit [0-9.]+ s, clock ([0-9.]+) s"
            + ("$" if declined else r", inventory [0-9.]+ s$")
        )

        def warned_a_lease_in_clock() -> bool:
            return any(
                (match := phases.search(record.getMessage())) is not None
                and float(match.group(1)) >= _LEASE
                for record in caplog.records
                if record.getMessage().startswith(
                    "Distributed Stop owner renewal was slow"
                )
            )

        await _wait_for(warned_a_lease_in_clock)
        if declined:
            over = heartbeat.lease_over(owner_id)
            assert over is not None and over.over.outcome == LEASE_ENDED
            assert over.over.clock is not None
            assert over.phases[-1][0] == PHASE_CLOCK
        else:
            # The fence pointed the heartbeat at a fresh identity while the
            # attempt was held, so the held attempt is the owner's newest.
            accepted = heartbeat.latest_accepted(owner_id)
            assert accepted is not last
            assert [name for name, _seconds in accepted.phases][-2:] == [
                PHASE_CLOCK,
                "inventory",
            ]
    finally:
        gate.release()
        await _finish(agent, turn)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.parametrize("registry_state", ["fenced", "unfenced"])
async def test_4300_an_over_outcome_about_another_identity_leaves_the_clock_state(
    stop_database, monkeypatch, registry_state
):
    """The current owner's row goes missing: its over outcome folds in its
    newest accepted renewal, which nothing on the loop had observed, and
    fences. The heartbeat then renews the candidate identity the registry
    will be re-established under, and that row goes missing too. That
    outcome is not about the current owner, so it fences nothing, and it
    leaves the registry's clock state as it was (P2-3): before this fix the
    newest accepted renewal, the candidate's, was folded in before the check
    that the outcome was about the current owner.

    ``fenced`` observes it as it arrives, on the fenced registry. A fenced
    registry returns before it compares owners, so ``unfenced`` observes it
    with the registry marked unfenced first, which pins the owner check
    itself. That state is set directly: one heartbeat thread cannot produce
    it, since it renews a candidate only while the registry is fenced, and
    never renews an identity again once a newer one has been renewed."""

    _database, store, registry = await stop_database.owner(lease=_PROMPT_LEASE)
    await _wait_for(lambda: registry._clock_gaps is not None)
    # From here only this test's own calls observe the heartbeat.
    await _stop_relay(registry)
    heartbeat = registry._heartbeat
    owner_id = registry._owner_id
    folded = registry._clock_renewal
    await _wait_for(lambda: heartbeat.latest_accepted(owner_id) is not folded)
    await store.lease_db.execute(
        "DELETE FROM stop_owner_leases WHERE owner_id = ?", (owner_id,)
    )
    await _wait_for(lambda: heartbeat.lease_over(owner_id) is not None)
    newest = heartbeat.latest_accepted(owner_id)

    # The current owner's outcome: folded, then fenced.
    registry._observe_owner_heartbeat()

    assert len(registry.fences) == 1, registry.fences
    assert _fence_reason(registry).startswith("owner lease row is missing"), (
        _fence_reason(registry)
    )
    assert registry._clock_renewal is newest
    candidate = registry._candidate_owner_id
    assert candidate != owner_id

    await _wait_for(lambda: heartbeat.latest_accepted(candidate) is not None)
    await store.lease_db.execute(
        "DELETE FROM stop_owner_leases WHERE owner_id = ?", (candidate,)
    )
    await _wait_for(lambda: heartbeat.lease_over(candidate) is not None)
    over = heartbeat.lease_over(candidate)
    assert heartbeat.latest() is over
    assert over.over.outcome == LEASE_MISSING and over.over.clock is not None
    unfolded = heartbeat.latest_renewed()
    assert unfolded.owner_id == candidate and unfolded is not newest
    before = (
        registry._clock_renewal,
        registry._clock_reading,
        registry._clock_gaps,
    )
    fence_reason = registry._fence_reason
    if registry_state == "unfenced":
        monkeypatch.setattr(registry, "_lease_lost", False)

    # Another identity's outcome: nothing fences, nothing is folded.
    assert registry._heartbeat_attempt() is over

    assert registry._clock_renewal is before[0]
    assert registry._clock_reading is before[1]
    assert registry._clock_gaps is before[2]
    assert len(registry.fences) == 1, registry.fences
    assert registry._fence_reason == fence_reason
    assert registry._owner_id == owner_id
    assert registry._lease_lost is (registry_state == "fenced")
