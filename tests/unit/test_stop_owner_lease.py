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
import os
import re
import sqlite3
import stat
import threading
import time
from datetime import datetime, timedelta
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from kestrel_sovereign.agent.invocation import InvocationSelfFencedError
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
    _RenewalGate,
    _ReplicaAgent,
    _SelfFencingReplicaAgent,
    _patch_heartbeat_renewal,
    _wait_for,
)
from tests.utils.postgres_schema import postgres_test_url

_LEASE = _HEALTHY_LEASE_SECONDS
_POLL = 0.02
# How late a fence or a delivery may be noticed: the relay looks every poll,
# and a loaded runner adds scheduling delay.
_SLACK = 0.3
_GAPS = (
    r"between the last two observed renewals the wall clock moved "
    r"([+-][0-9.]+) s and the monotonic clock ([+-][0-9.]+) s"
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

    async def store(self):
        database = await self.open()
        store = await open_distributed_invocation_store(database)
        self._stores.append(store)
        await store.ensure_schema()
        return database, store

    async def owner(self, *, lease: float = _LEASE, start: bool = True):
        database, store = await self.store()
        registry = DistributedInvocationRegistry(
            store, poll_seconds=_POLL, owner_lease_seconds=lease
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


def _record_fences(registry) -> None:
    """Keep ``(time.monotonic(), reason)`` of every fence on ``registry.fences``.

    The relay may re-establish ownership, which clears ``_fence_reason``,
    before a test reads it.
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


async def _wait_fence(registry, *, timeout: float = 10.0) -> float:
    """When the registry first fenced."""

    await _wait_for(lambda: bool(registry.fences), timeout=timeout)
    return registry.fences[0][0]


def _fence_reason(registry) -> str:
    return registry.fences[0][1]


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
            await asyncio.to_thread(self.release.wait, 30)
            raise ConnectionError("paused between attempts")
        if self.failing.is_set():
            raise ConnectionError("renewal store unavailable")
        return await original(store, owner_id, **kwargs)

    async def hold(self, owner_id: str) -> None:
        self.owner_id = owner_id
        self.entered.clear()
        self.armed.set()
        assert await asyncio.to_thread(self.entered.wait, 30)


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
    host = await AsyncDatabase.sqlite(str(host_path))
    store = await open_distributed_invocation_store(host)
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

    heartbeat = OwnerHeartbeat(
        heartbeat_database_opener(store._db, store.lease_db),
        renew,
        interval_seconds=0.05,
    )
    try:
        await store.ensure_schema()
        heartbeat.start("step-0-owner")
        await _wait_for(lambda: heartbeat.latest() is not None)
    finally:
        retired = await heartbeat.stop(timeout=10)
        await store.close_lease_database()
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
    stop_database,
):
    database, store, registry = await stop_database.owner()
    agent = _ReplicaAgent(f"did:test:s1-{_suffix()}")
    agent.cancel_current_request = MagicMock(return_value=True)
    generation_id = await _admit(registry, agent)
    peer_database, peer = await stop_database.store()
    holder = transaction = None
    try:
        if stop_database.backend == "sqlite":
            holder = sqlite3.connect(
                str(stop_database.path),
                isolation_level=None,
                timeout=10,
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
        while time.monotonic() - held_at < 3 * _LEASE:
            assert not registry._lease_lost, registry.owner_fence_reason
            await asyncio.sleep(_POLL)
        accepted = registry._heartbeat.latest_accepted(registry._owner_id)
        assert accepted.started > held_at + 2 * _LEASE
        if stop_database.backend == "sqlite":
            holder.rollback()
            holder.close()
        else:
            try:
                await transaction.rollback()
            finally:
                await holder.close()
        holder = None

        await peer.mark_turn(agent.agent_id, "turn")
        marked_at = time.monotonic()
        await _wait_for(lambda: agent.cancel_current_request.called, timeout=10)
        assert time.monotonic() - marked_at < _LEASE
        agent.cancel_current_request.assert_called_with(request_id="turn", generation=1)
        assert not registry._lease_lost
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
        timeout=10,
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
            assert not registry._lease_lost, registry.owner_fence_reason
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
            written = await asyncio.wait_for(write, timeout=30)
    assert written == 1
    assert not registry._lease_lost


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
        # The loop is held past the lease, and past the heartbeat's release;
        # the heartbeat has already found the lapse before the loop runs.
        time.sleep(_LEASE + 0.4)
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
    _database, store, registry = await stop_database.owner()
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

    assert fenced_at - declared_at < 2 * _POLL + _SLACK
    assert _fence_reason(registry).startswith("owner lease was declared ended")
    assert re.search(_GAPS, _fence_reason(registry))
    assert registry._heartbeat.lease_over(owner_id).over.outcome == LEASE_ENDED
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
    assert not registry._lease_lost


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
        gate.open()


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


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s7_the_lease_file_and_its_wal_and_shm_are_private(tmp_path):
    from kestrel_sovereign.host_features.storage import HostStorageError

    previous = os.umask(0o022)
    lease_path = stop_owner_lease_database_path(tmp_path / "host.db")
    family = [lease_path, *(lease_path.with_name(lease_path.name + suffix) for suffix in ("-wal", "-shm"))]
    try:
        host = await AsyncDatabase.sqlite(str(tmp_path / "host.db"))
        store = await open_distributed_invocation_store(host)
        try:
            await store.lease.insert_if_absent("s7-owner")
            assert await store.lease.renew("s7-owner") == 1
            modes = {member: stat.S_IMODE(member.stat().st_mode) for member in family}
        finally:
            await store.close_lease_database()
            await host.close()
        assert modes == {member: 0o600 for member in family}, modes

        # A lease file a looser process left behind is restricted on open.
        lease_path.chmod(0o644)
        host = await AsyncDatabase.sqlite(str(tmp_path / "host.db"))
        store = await open_distributed_invocation_store(host)
        try:
            reopened = stat.S_IMODE(lease_path.stat().st_mode)
        finally:
            await store.close_lease_database()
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


async def _turning_owner(stop_database, *, lease: float = _LEASE):
    database, store, registry = await stop_database.owner(lease=lease)
    agent = _SelfFencingReplicaAgent(f"did:test:clock-{_suffix()}")
    registry.attach(agent)
    turn = asyncio.create_task(agent.run_turn("clock-turn"))
    await asyncio.wait_for(agent.operation_started.wait(), timeout=10)
    (generation_id,) = tuple(registry._active)
    # Two observed renewals, so a fence can name the clocks' gaps.
    await _wait_for(lambda: registry._clock_gaps is not None)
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
        assert not registry.fences, _fence_reason(registry)
        jump = next(gaps for gaps in folded if gaps is not None and gaps.discontinuity)
        assert jump.wall_seconds >= 5.0
        assert jump.monotonic_seconds < _LEASE
        await asyncio.sleep(3 * _LEASE)

        assert not registry._lease_lost, registry.owner_fence_reason
        agent.release_operation.set()
        assert await asyncio.wait_for(turn, timeout=10) == "clock-turn"
        assert not registry._lease_lost
    finally:
        gate.open()
        await _finish(agent, turn)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s9_a_wall_clock_jump_with_a_stop_declaring_first_fences_as_declared(
    stop_database, monkeypatch
):
    # A lease long enough that the parked heartbeat cannot lapse first.
    lease = 2.0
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
        gate.open()
        opened_at = time.monotonic()

        with pytest.raises(InvocationSelfFencedError):
            await asyncio.wait_for(turn, timeout=10)
        assert registry.fences[0][0] - opened_at < 2 * _POLL + _SLACK
        assert _fence_reason(registry).startswith("owner lease was declared ended")
        assert re.search(_GAPS, _fence_reason(registry))
        assert await _row_owner(
            database, generation_id, "stop_unresolved_invocations"
        ) == owner_id
    finally:
        gate.open()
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
        gate.open()
        await _finish(agent, turn)


# --------------------------------------------------------------------------
# S12: a blocked loop with an on-time heartbeat fences nothing.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_s12_a_loop_blocked_three_leases_with_an_on_time_heartbeat_fences_nothing(
    stop_database,
):
    _database, _store, registry, agent, turn, _generation_id = await _turning_owner(
        stop_database
    )
    try:
        time.sleep(3 * _LEASE)
        await asyncio.sleep(5 * _POLL)

        assert not registry._lease_lost, registry.owner_fence_reason
        assert not turn.done()
        agent.release_operation.set()
        assert await asyncio.wait_for(turn, timeout=10) == "clock-turn"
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


async def _main_renewal(database, owner_id: str) -> None:
    """Main's renewal of one owner's rows, before #4280 (`e578cc9fe`).

    ``_poll_owner_transaction``: inside one write transaction, the owner's
    rows locked, one reading of the database clock, written through
    ``database_timestamp_text`` to every live row of the owner's.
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
    last_committed = time.monotonic()

    async def old_owner() -> None:
        nonlocal last_committed
        while renewing:
            await _main_renewal(old_owner_database, owner_id)
            last_committed = time.monotonic()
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
        assert time.monotonic() - last_committed < _LEASE + 2.0
        await asyncio.sleep(_POLL)
    # Not before its last renewal was a lease old.
    assert time.monotonic() - last_committed >= _LEASE - 0.05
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
            f"WHERE generation_id IN (?) "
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
        assert await _row_owner(database, generation_id, "stop_unresolved_invocations")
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
    _database, _store, registry = await stop_database.owner()
    agent = _ReplicaAgent(f"did:test:s14-{_suffix()}")
    await _admit(registry, agent)
    slow, slow_done, failing = threading.Event(), threading.Event(), threading.Event()
    original = StopOwnerLeaseStore.renew

    async def slow_renew(lease, owner_id, phase=None):
        if slow.is_set() and threading.current_thread().name == THREAD_NAME:
            slow.clear()
            await asyncio.sleep(0.75 * _LEASE)
            try:
                return await original(lease, owner_id, phase)
            finally:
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
    assert await asyncio.to_thread(slow_done.wait, 30)
    await _wait_for(
        lambda: registry._heartbeat.latest_renewed().finished
        - registry._heartbeat.latest_renewed().started
        >= 0.7 * _LEASE
    )
    slow_renewal = registry._heartbeat.latest_renewed()

    fenced_at = await _wait_fence(registry)

    assert fenced_at - slow_renewal.started >= _LEASE - 0.02
    assert fenced_at - slow_renewal.started < _LEASE + _SLACK
    assert _fence_reason(registry).startswith("owner lease not renewed for ")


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

    await store.lease_db.execute(
        "DELETE FROM stop_owner_leases WHERE owner_id = ?", (owner_id,)
    )
    await _wait_fence(registry)
    await asyncio.sleep(25 * _POLL)

    assert _fence_reason(registry).startswith("owner lease row is missing")
    assert registry._heartbeat.lease_over(owner_id).over.outcome == LEASE_MISSING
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
            assert await asyncio.to_thread(established.wait, 30)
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
        await reacquire()
        if second_owner or registry._lease_lost:
            return
        second_owner.append(registry._owner_id)
        established.set()
        # Hold this loop until the heartbeat publishes the new identity's lease
        # as over, so the admission's own check sees it, not the relay's.
        deadline = time.monotonic() + 10
        while heartbeat.lease_over(registry._owner_id) is None:
            assert time.monotonic() < deadline
            time.sleep(0.005)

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
    observer = await AsyncDatabase.sqlite(
        str(stop_owner_lease_database_path(sqlite_stop_database.path)),
        schema_initializer=_no_schema,
    )
    holder = sqlite3.connect(
        str(sqlite_stop_database.path),
        isolation_level=None,
        timeout=10,
        check_same_thread=False,
    )
    reap = None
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
        holder.rollback()
        holder.close()
        reaped = None if reap is None else await asyncio.wait_for(reap, timeout=30)
        await observer.close()
    assert reaped == (generation_id,)
    assert await _row_owner(database, generation_id, "stop_unresolved_invocations") == owner_id
