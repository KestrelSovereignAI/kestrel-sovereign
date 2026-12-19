from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import sqlite3
import threading
from contextlib import asynccontextmanager, closing
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from kestrel_sovereign.hold import (
    HoldAction,
    HoldAuthority,
    HoldDisposition,
    HoldIdempotencyConflict,
    HoldReceipt,
    HoldScope,
    HoldStateError,
    HoldStore,
)
from kestrel_sovereign.hold.state import (
    _HOLD_SCHEMA_TABLES,
    _POSTGRES_EVIDENCE_LOCK,
    _WITNESS_BACKFILL,
    HoldCorruptStateError,
    _HistoryAnchorFormat,
    HoldDatabaseSnapshot,
    PostgresHoldCustodySnapshot,
    _latch_from_row,
    _postgres_custody_locks,
    _read_postgres_hold_custody_snapshot,
    _receipt_from_row,
    _sqlite_hold_snapshot,
    _terminal_authority_ids,
    hold_history_anchor_path,
    hold_initialization_witness_path,
    hold_sqlite_custody_marker_path,
    initialize_postgres_hold_databases,
    postgres_hold_custody_binding_payload,
    preflight_postgres_hold_custody,
    validate_hold_readiness_snapshot,
    validate_postgres_hold_custody,
    validate_postgres_hold_readiness_snapshot,
    validate_sqlite_hold_readiness,
)
from kestrel_sovereign.host_features.context import (
    build_host_context,
    close_host_context_resources,
)
from kestrel_sovereign.storage.async_database import AsyncDatabase
from tests.utils.postgres_schema import (
    disposable_postgres_schema,
    postgres_test_url,
    with_search_path,
)


@pytest.fixture
async def hold_db(tmp_path):
    db = await AsyncDatabase.sqlite(str(tmp_path / "host.db"))
    store = HoldStore(db)
    await store.ensure_schema()
    try:
        yield db, store
    finally:
        await db.close()


async def _create_legacy_hold_tables(db) -> None:
    """Create the pre-witness Hold tables used by upgrade regressions."""

    await db.execute(
        "CREATE TABLE hold_latches ("
        "scope TEXT NOT NULL, target_id TEXT NOT NULL, "
        "active INTEGER NOT NULL DEFAULT 0, "
        "hold_receipt_id TEXT NOT NULL DEFAULT '', "
        "reason TEXT NOT NULL DEFAULT '', actor_id TEXT NOT NULL DEFAULT '', "
        "set_at TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0, "
        "PRIMARY KEY (scope, target_id))"
    )
    await db.execute(
        "CREATE TABLE hold_receipts ("
        "receipt_id TEXT NOT NULL PRIMARY KEY, operation_id TEXT NOT NULL, "
        "action TEXT NOT NULL, disposition TEXT NOT NULL, scope TEXT NOT NULL, "
        "target_id TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '', "
        "actor_id TEXT NOT NULL, occurred_at TEXT NOT NULL, "
        "expected_hold_receipt_id TEXT NOT NULL DEFAULT '', "
        "prior_hold_receipt_id TEXT NOT NULL DEFAULT '', "
        "resulting_hold_receipt_id TEXT NOT NULL DEFAULT '')"
    )


async def _create_hold_schema_migrations(db) -> None:
    """Add the migration ledger an anchored (un-migrated v1) schema carries."""

    await db.execute(
        "CREATE TABLE hold_schema_migrations (name TEXT NOT NULL PRIMARY KEY)"
    )


class _PostgresCustodyFacade:
    """Minimal two-domain PostgreSQL metadata/cluster double."""

    backend_type = "postgres"

    def __init__(self, cluster, *, domain_identity=None, backend=None):
        self.cluster = cluster
        self.metadata = {}
        if domain_identity is not None:
            self.metadata["hold_rollback_domain_id_v1"] = domain_identity
        self.backend = backend if backend is not None else self

    @asynccontextmanager
    async def advisory_locks(self, _keys, **_kwargs):
        yield

    async def fetchall(self, query, params=()):
        if "pg_control_system" in query:
            return [(self.cluster,)]
        value = self.metadata.get(params[1])
        return [] if value is None else [(value,)]

    async def execute(self, query, params=()):
        if query.startswith("INSERT"):
            self.metadata.setdefault(params[1], params[2])
        elif query.startswith("DELETE"):
            self.metadata.pop(params[1], None)


@pytest.mark.asyncio
async def test_postgres_advisory_lock_rejects_unvalidated_lock_session_cluster(
    monkeypatch,
):
    """The connection owning a custody lock must be on the probed cluster."""

    from kestrel_sovereign.storage.db.interface import QueryError
    from kestrel_sovereign.storage.db.postgres import PostgresBackend

    class _Connection:
        def __init__(self):
            self.executed = []
            self.terminated = False

        def get_server_pid(self):
            return 3569

        def is_closed(self):
            return self.terminated

        def add_termination_listener(self, callback):
            self.listener = callback

        def remove_termination_listener(self, callback):
            assert callback == self.listener

        async def fetchval(self, query, *_params):
            assert "pg_control_system" in query
            return "cluster-selected-by-load-balancer"

        async def execute(self, query, *params):
            self.executed.append((query, params))

        def terminate(self):
            self.terminated = True

        async def close(self):
            self.terminated = True

    connection = _Connection()

    backend = object.__new__(PostgresBackend)
    pool = object()
    monkeypatch.setattr(
        backend,
        "_ensure_advisory_pool",
        AsyncMock(return_value=pool),
    )
    # Structural cluster-selection proof only. The canonical native checkout
    # now owns reset separately; actual asyncpg retirement is integration-tested.
    @asynccontextmanager
    async def checkout(selected, *, admit_work):
        assert selected is pool and admit_work is False
        yield connection, None

    monkeypatch.setattr(backend, "_tracked_pool_checkout", checkout)

    with pytest.raises(QueryError, match="validated PostgreSQL cluster"):
        async with backend.advisory_locks(
            (_POSTGRES_EVIDENCE_LOCK,),
            expected_cluster_identity="cluster-validated-by-operational-pool",
        ):
            pytest.fail("a lock on the wrong cluster was admitted")

    assert connection.executed == []
    assert connection.terminated


@pytest.mark.asyncio
async def test_postgres_operational_session_routes_queries_on_checked_connection():
    """The checked connection, not a second pool selection, serves Hold I/O."""

    import contextvars

    from kestrel_sovereign.storage.db.postgres import PostgresBackend

    calls = []

    class _Connection:
        async def fetchval(self, query, *_params):
            calls.append(("identity", query))
            return "cluster-a"

        async def fetch(self, query, *params):
            calls.append(("query", query, params))
            return [{"value": 42}]

    connection = _Connection()

    class _Acquire:
        async def __aenter__(self):
            return connection

        async def __aexit__(self, *_args):
            return None

    class _Pool:
        def acquire(self):
            return _Acquire()

        async def fetch(self, *_args):
            pytest.fail("query escaped the checked operational connection")

    backend = object.__new__(PostgresBackend)
    backend._pool = _Pool()
    backend._txn_conn_var = contextvars.ContextVar("pg_txn_conn", default=None)
    backend._operational_conn_var = contextvars.ContextVar(
        "pg_operational_conn", default=None
    )

    async with backend.operational_session(
        expected_cluster_identity="cluster-a",
    ):
        assert await backend.fetch_all("SELECT ?", (42,)) == [(42,)]

    assert calls[0][0] == "identity"
    assert calls[1] == ("query", "SELECT $1", (42,))


@pytest.mark.asyncio
async def test_postgres_operational_session_owned_child_reuses_checked_connection():
    """Cancellation cleanup cannot deadlock behind its parent's one-slot pool."""

    import contextvars

    from kestrel_sovereign.storage.db.postgres import PostgresBackend

    calls = []

    class _Connection:
        async def fetchval(self, query, *_params):
            calls.append(("identity", query))
            return "cluster-a"

        async def fetch(self, query, *params):
            calls.append(("query", query, params, asyncio.current_task()))
            return [{"value": 42}]

    connection = _Connection()

    class _Acquire:
        async def __aenter__(self):
            calls.append(("acquire",))
            return connection

        async def __aexit__(self, *_args):
            calls.append(("release",))

    class _Pool:
        def acquire(self):
            return _Acquire()

        async def fetch(self, *_args):
            pytest.fail("owned child escaped the checked connection")

    backend = object.__new__(PostgresBackend)
    backend._pool = _Pool()
    backend._txn_conn_var = contextvars.ContextVar("pg_txn_conn", default=None)
    backend._operational_conn_var = contextvars.ContextVar(
        "pg_operational_conn", default=None
    )

    async with backend.operational_session(
        expected_cluster_identity="cluster-a",
    ):
        rows = await asyncio.create_task(backend.fetch_all("SELECT ?", (42,)))

    assert rows == [(42,)]
    assert [call[0] for call in calls] == [
        "acquire",
        "identity",
        "query",
        "release",
    ]


@pytest.mark.asyncio
async def test_postgres_custody_locks_bind_each_session_to_probed_cluster():
    """Hold passes each sorted custody identity to the exact lock session."""

    calls = []

    class _Backend:
        def __init__(self, label):
            self.label = label

        @asynccontextmanager
        async def advisory_locks(
            self,
            keys,
            *,
            expected_cluster_identity=None,
        ):
            calls.append((self.label, keys, expected_cluster_identity))
            yield

    async with _postgres_custody_locks(
        _Backend("primary"),
        _Backend("evidence"),
        primary_cluster="cluster-z",
        evidence_cluster="cluster-a",
    ):
        pass

    assert calls == [
        ("evidence", (_POSTGRES_EVIDENCE_LOCK,), "cluster-a"),
        ("primary", (_POSTGRES_EVIDENCE_LOCK,), "cluster-z"),
    ]


@pytest.mark.asyncio
async def test_postgres_custody_metadata_probe_is_bound_to_current_schema():
    """A public metadata table cannot impersonate a fresh tenant schema."""

    queries = []

    class _Backend:
        async def fetch_all(self, query, _params=()):
            queries.append(query)
            if "pg_control_system" in query:
                return [("cluster-a",)]
            if "to_regclass" in query:
                assert "current_schema()" in query
                return [(None,)]
            raise AssertionError(f"unexpected query: {query}")

    snapshot = await _read_postgres_hold_custody_snapshot(
        _Backend(),
        label="primary",
    )

    assert snapshot == PostgresHoldCustodySnapshot(cluster_identity="cluster-a")
    assert any("current_schema()" in query for query in queries)


@pytest.mark.asyncio
async def test_postgres_custody_snapshot_pins_one_operational_session():
    """Cluster identity and custody rows come from one physical connection."""

    class _Backend:
        def __init__(self):
            self.session_depth = 0

        @asynccontextmanager
        async def operational_session(self):
            self.session_depth += 1
            try:
                yield
            finally:
                self.session_depth -= 1

        async def fetch_all(self, query, _params=()):
            assert self.session_depth == 1
            if "pg_control_system" in query:
                return [("cluster-a",)]
            if "to_regclass" in query:
                return [(None,)]
            raise AssertionError(f"unexpected query: {query}")

    snapshot = await _read_postgres_hold_custody_snapshot(
        _Backend(),
        label="primary",
    )

    assert snapshot == PostgresHoldCustodySnapshot(cluster_identity="cluster-a")


def test_readiness_rejects_duplicate_rows_before_predicting_index_repair(tmp_path):
    """A free index name is not proof that legacy duplicates are repairable."""

    connection = sqlite3.connect(tmp_path / "duplicate-migration.db")
    try:
        connection.execute("CREATE TABLE hold_schema_migrations (name TEXT)")
        connection.execute(
            "INSERT INTO hold_schema_migrations VALUES (?)",
            (_WITNESS_BACKFILL,),
        )
        connection.execute(
            "INSERT INTO hold_schema_migrations VALUES (?)",
            (_WITNESS_BACKFILL,),
        )
        snapshot = _sqlite_hold_snapshot(connection)
    finally:
        connection.close()

    with pytest.raises(
        HoldCorruptStateError,
        match="cannot enforce its required name unique key",
    ):
        validate_hold_readiness_snapshot(
            snapshot=snapshot,
            initialization_witness=None,
            history_anchor=None,
            history_candidate=None,
            bootstrap_intent=None,
        )


@pytest.mark.asyncio
async def test_absent_hold_table_accepts_occupied_repair_index_name(tmp_path):
    """Fresh inline PKs remain bootable when a planned repair name is occupied."""

    db = await AsyncDatabase.sqlite(str(tmp_path / "occupied-repair-name.db"))
    await db.execute("CREATE TABLE unrelated (scope TEXT, target_id TEXT)")
    await db.execute(
        "CREATE UNIQUE INDEX idx_hold_latches_scope_target_unique "
        "ON unrelated(scope, target_id)"
    )
    try:
        store = HoldStore(db)
        await store.ensure_schema()
        assert await store.read_boot_state() == ()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_host_and_agent_holds_compose_and_release_independently(hold_db):
    _db, store = hold_db
    host = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope=HoldScope.HOST,
        actor_id="did:sovereign:operator",
        reason="fleet investigation",
        operation_id="hold-host-1",
    )
    agent = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope=HoldScope.AGENT,
        target_id="did:agent:kite",
        actor_id="did:sovereign:operator",
        reason="agent investigation",
        operation_id="hold-agent-1",
    )

    effective = await store.get_effective("did:agent:kite")
    assert effective.held
    assert effective.sources == (HoldScope.HOST, HoldScope.AGENT)
    assert effective.host == host.current
    assert effective.agent == agent.current

    released = await store.release_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope=HoldScope.HOST,
        actor_id="did:sovereign:operator",
        reason="fleet cleared",
        operation_id="release-host-1",
        expected_hold_receipt_id=host.receipt.receipt_id,
    )
    assert released.receipt.disposition is HoldDisposition.APPLIED
    assert released.current is None

    effective = await store.get_effective("did:agent:kite")
    assert effective.held
    assert effective.host is None
    assert effective.agent == agent.current


@pytest.mark.asyncio
async def test_effective_read_validates_global_history_once(hold_db, monkeypatch):
    """One effective snapshot pays for one complete history validation."""

    _db, store = hold_db
    validate_history = store._assert_global_history_intact
    history_validations = 0

    async def _count_history_validation() -> None:
        nonlocal history_validations
        history_validations += 1
        await validate_history()

    monkeypatch.setattr(
        store,
        "_assert_global_history_intact",
        _count_history_validation,
    )

    await store.get_effective("did:agent:kite")

    assert history_validations == 1


@pytest.mark.asyncio
async def test_state_and_receipts_survive_database_restart(tmp_path):
    path = tmp_path / "host.db"
    first_db = await AsyncDatabase.sqlite(str(path))
    first = HoldStore(first_db)
    await first.ensure_schema()
    mutation = await first.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:durable",
        actor_id="did:sovereign:operator",
        reason="leave down",
        operation_id="durable-operation",
    )
    await first_db.close()

    second_db = await AsyncDatabase.sqlite(str(path))
    second = HoldStore(second_db)
    await second.ensure_schema()
    try:
        restored = await second.get_effective("did:agent:durable")
        boot_state = await second.read_boot_state()
        receipt = await second.get_receipt("durable-operation")
        assert restored.agent == mutation.current
        assert boot_state == (mutation.current,)
        assert receipt == mutation.receipt
        assert datetime.fromisoformat(receipt.occurred_at).tzinfo is not None
    finally:
        await second_db.close()


@pytest.mark.asyncio
async def test_sqlite_custody_survives_complete_data_root_relocation(tmp_path):
    """Mount-point changes preserve a stopped database and all its witnesses."""

    original_root = tmp_path / "original-root"
    original_root.mkdir(mode=0o700)
    original_db = original_root / "host-features.db"
    context = await build_host_context(db_path=str(original_db))
    assert context.hold_store is not None, context.backend_error
    mutation = await context.hold_store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:relocated",
        actor_id="did:operator:sovereign",
        reason="preserve root-relative custody",
        operation_id="relocation-hold",
    )
    await close_host_context_resources(context)

    relocated_root = tmp_path / "relocated-root"
    original_root.rename(relocated_root)
    reopened = await build_host_context(
        db_path=str(relocated_root / "host-features.db")
    )
    try:
        assert reopened.hold_store is not None, reopened.backend_error
        state = await reopened.hold_store.get_effective("did:agent:relocated")
        assert state.agent is not None
        assert state.agent.hold_receipt_id == mutation.receipt.receipt_id
    finally:
        await close_host_context_resources(reopened)


@pytest.mark.skipif(os.name == "nt", reason="POSIX custody modes only")
@pytest.mark.parametrize("artifact", ["history", "lock"])
@pytest.mark.asyncio
async def test_sqlite_readiness_refuses_insecure_evidence_without_hardening_it(
    tmp_path,
    artifact,
):
    """Doctor may observe insecure custody, but must never repair it."""

    parent = tmp_path / "host-data"
    parent.mkdir(mode=0o700)
    database = parent / "host-features.db"
    context = await build_host_context(db_path=str(database))
    assert context.hold_store is not None, context.backend_error
    await close_host_context_resources(context)

    history = hold_history_anchor_path(database)
    target = history if artifact == "history" else Path(f"{history}.lock")
    assert target.exists()
    target.chmod(0o644)

    with pytest.raises(HoldStateError, match="mode 0600"):
        validate_sqlite_hold_readiness(database)

    assert target.stat().st_mode & 0o777 == 0o644


@pytest.mark.skipif(os.name == "nt", reason="POSIX custody modes only")
def test_sqlite_readiness_accounts_for_default_parent_runtime_hardening(tmp_path):
    """Doctor accepts a runtime-owned default directory that boot will chmod."""

    parent = tmp_path / "host-data"
    parent.mkdir(mode=0o500)

    assert validate_sqlite_hold_readiness(
        parent / "host-features.db",
        runtime_hardens_parent=True,
    ) == ()
    assert parent.stat().st_mode & 0o777 == 0o500


@pytest.mark.skipif(os.name == "nt", reason="POSIX custody modes only")
def test_sqlite_readiness_rejects_view_colliding_with_hold_table(tmp_path):
    """A schema object cannot hide the Hold table runtime must create."""

    parent = tmp_path / "host-data"
    parent.mkdir(mode=0o700)
    database = parent / "host-features.db"
    connection = sqlite3.connect(database)
    try:
        connection.execute("CREATE VIEW hold_latches AS SELECT 1 AS active")
        connection.commit()
    finally:
        connection.close()
    database.chmod(0o600)

    with pytest.raises(HoldCorruptStateError, match="non-table.*hold_latches"):
        validate_sqlite_hold_readiness(database)


@pytest.mark.asyncio
async def test_receipt_primary_key_is_explicitly_not_null(hold_db):
    db, _store = hold_db
    columns = await db.fetchall("PRAGMA table_info(hold_receipts)")
    receipt_id = next(row for row in columns if row[1] == "receipt_id")
    assert receipt_id[3] == 1


@pytest.mark.asyncio
async def test_content_witness_lookup_has_target_index(hold_db):
    db, _store = hold_db
    columns = await db.fetchall(
        "PRAGMA index_info(idx_hold_receipt_content_witnesses_target)"
    )
    assert [row[2] for row in columns] == ["scope", "target_id"]


def test_existing_null_receipt_identity_fails_closed_on_read() -> None:
    with pytest.raises(HoldCorruptStateError, match="missing required evidence"):
        _receipt_from_row(
            (
                None,
                "legacy-operation",
                "release",
                "already_in_state",
                "agent",
                "did:agent:kite",
                "legacy import",
                "did:sovereign:operator",
                "2026-08-28T00:00:00+00:00",
                "expected-receipt",
                "",
                "",
            )
        )


@pytest.mark.parametrize("timestamp", ["not-a-timestamp", "2026-08-28T00:00:00"])
def test_malformed_or_naive_receipt_timestamp_fails_closed(timestamp) -> None:
    with pytest.raises(HoldCorruptStateError, match="receipt timestamp"):
        _receipt_from_row(
            (
                "receipt-id",
                "legacy-operation",
                "hold",
                "applied",
                "agent",
                "did:agent:kite",
                "legacy import",
                "did:sovereign:operator",
                timestamp,
                "",
                "",
                "receipt-id",
            )
        )


@pytest.mark.parametrize("timestamp", ["not-a-timestamp", "2026-08-28T00:00:00"])
def test_malformed_or_naive_latch_timestamp_fails_closed(timestamp) -> None:
    with pytest.raises(HoldCorruptStateError, match="latch timestamp"):
        _latch_from_row(
            (
                "agent",
                "did:agent:kite",
                1,
                "receipt-id",
                "legacy import",
                "did:sovereign:operator",
                timestamp,
                1,
            )
        )


@pytest.mark.parametrize("field_index", [0, 1, 5, 6, 7, 8])
def test_whitespace_only_required_receipt_evidence_fails_closed(field_index) -> None:
    row = [
        "receipt-id",
        "legacy-operation",
        "hold",
        "applied",
        "agent",
        "did:agent:kite",
        "legacy import",
        "did:sovereign:operator",
        "2026-08-28T00:00:00+00:00",
        "",
        "",
        "receipt-id",
    ]
    row[field_index] = "   "

    with pytest.raises(HoldCorruptStateError, match="invariant"):
        _receipt_from_row(tuple(row))


@pytest.mark.parametrize("field_index", [1, 3, 4, 5])
def test_whitespace_only_required_latch_evidence_fails_closed(field_index) -> None:
    row = [
        "agent",
        "did:agent:kite",
        1,
        "receipt-id",
        "legacy import",
        "did:sovereign:operator",
        "2026-08-28T00:00:00+00:00",
        1,
    ]
    row[field_index] = "   "

    with pytest.raises(HoldCorruptStateError, match="missing|required"):
        _latch_from_row(tuple(row))


@pytest.mark.parametrize("field_index", [1, 7, 8])
@pytest.mark.parametrize("bad_value", [None, 42])
def test_existing_invalid_required_receipt_evidence_fails_closed_on_read(
    field_index,
    bad_value,
) -> None:
    row = [
        "receipt-id",
        "legacy-operation",
        "hold",
        "applied",
        "agent",
        "did:agent:kite",
        "legacy import",
        "did:sovereign:operator",
        "2026-08-28T00:00:00+00:00",
        "",
        "",
        "receipt-id",
    ]
    row[field_index] = bad_value

    with pytest.raises(
        HoldCorruptStateError,
        match="missing required evidence|invalid evidence types",
    ):
        _receipt_from_row(tuple(row))


@pytest.mark.asyncio
@pytest.mark.parametrize("projection_loss", ["delete", "reset"])
@pytest.mark.parametrize("operation", ["get", "effective", "set", "release"])
async def test_surviving_hold_authority_fails_closed_after_projection_loss(
    hold_db,
    projection_loss,
    operation,
):
    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:sovereign:operator",
        reason="leave stopped",
        operation_id="hold-before-projection-loss",
    )
    if projection_loss == "delete":
        await db.execute(
            "DELETE FROM hold_latches WHERE scope = ? AND target_id = ?",
            ("agent", "did:agent:kite"),
        )
    else:
        await db.execute(
            "UPDATE hold_latches SET active = 0, hold_receipt_id = '', "
            "reason = '', actor_id = '', set_at = '' "
            "WHERE scope = ? AND target_id = ?",
            ("agent", "did:agent:kite"),
        )

    with pytest.raises(HoldCorruptStateError, match="active Hold authority"):
        if operation == "get":
            await store.get_hold("agent", "did:agent:kite")
        elif operation == "effective":
            await store.get_effective("did:agent:kite")
        elif operation == "set":
            await store.set_hold(
                authority=HoldAuthority.SOVEREIGN,
                scope="agent",
                target_id="did:agent:kite",
                actor_id="did:sovereign:operator",
                reason="do not overwrite missing projection",
                operation_id="set-after-projection-loss",
            )
        else:
            await store.release_hold(
                authority=HoldAuthority.SOVEREIGN,
                scope="agent",
                target_id="did:agent:kite",
                actor_id="did:sovereign:operator",
                reason="do not release missing projection",
                operation_id="release-after-projection-loss",
                expected_hold_receipt_id=held.receipt.receipt_id,
            )


@pytest.mark.asyncio
async def test_cyclic_applied_hold_history_fails_closed_when_projection_is_unheld(
    hold_db,
):
    db, store = hold_db
    first = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:sovereign:operator",
        reason="first hold",
        operation_id="cycle-first",
    )
    second = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:sovereign:operator",
        reason="second hold",
        operation_id="cycle-second",
    )
    await db.execute(
        "UPDATE hold_receipts SET prior_hold_receipt_id = ? "
        "WHERE receipt_id = ?",
        (second.receipt.receipt_id, first.receipt.receipt_id),
    )
    await db.execute(
        "UPDATE hold_latches SET active = 0, hold_receipt_id = '', "
        "reason = '', actor_id = '', set_at = '' "
        "WHERE scope = ? AND target_id = ?",
        ("agent", "did:agent:kite"),
    )

    with pytest.raises(HoldCorruptStateError, match="cycle"):
        await store.get_hold("agent", "did:agent:kite")


@pytest.mark.asyncio
async def test_inactive_revision_rejects_deleted_closed_receipt_chain(hold_db):
    """Mutation tripwire: an empty graph cannot erase proven prior mutations."""

    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:closed-history",
        actor_id="did:sovereign:operator",
        reason="closed history",
        operation_id="closed-history-hold",
    )
    await store.release_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:closed-history",
        actor_id="did:sovereign:operator",
        reason="closed history release",
        operation_id="closed-history-release",
        expected_hold_receipt_id=held.receipt.receipt_id,
    )
    await db.execute(
        "DELETE FROM hold_receipts WHERE scope = ? AND target_id = ?",
        ("agent", "did:agent:closed-history"),
    )

    # Either the target-local revision witness or the global append-only
    # operation tombstone may detect the deletion first. Both are the same
    # required fail-closed outcome.
    with pytest.raises(HoldCorruptStateError):
        await store.get_effective("did:agent:closed-history")


@pytest.mark.asyncio
async def test_deleted_non_applied_receipt_cannot_reapply_old_operation(hold_db):
    """The receipt-count witness covers idempotent audit outcomes too."""

    db, store = hold_db
    first = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:non-applied-loss",
        actor_id="did:sovereign:operator",
        reason="first reason",
        operation_id="first-applied",
    )
    duplicate = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:non-applied-loss",
        actor_id="did:sovereign:operator",
        reason="first reason",
        operation_id="old-idempotent-operation",
    )
    assert duplicate.receipt.disposition is HoldDisposition.ALREADY_IN_STATE
    replacement = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:non-applied-loss",
        actor_id="did:sovereign:operator",
        reason="newer reason",
        operation_id="newer-applied",
    )
    assert replacement.receipt.receipt_id != first.receipt.receipt_id
    await db.execute(
        "DELETE FROM hold_receipts WHERE operation_id = ?",
        ("old-idempotent-operation",),
    )

    with pytest.raises(HoldCorruptStateError, match="receipt-count"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:non-applied-loss",
            actor_id="did:sovereign:operator",
            reason="first reason",
            operation_id="old-idempotent-operation",
        )

    with pytest.raises(HoldCorruptStateError, match="missing receipt"):
        await store.get_receipt("old-idempotent-operation")
    with pytest.raises(HoldCorruptStateError, match="receipt-count"):
        await store.get_hold("agent", "did:agent:non-applied-loss")


@pytest.mark.asyncio
async def test_release_rejects_latch_rewound_to_consumed_hold_authority(hold_db):
    db, store = hold_db
    first = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:sovereign:operator",
        reason="first hold",
        operation_id="rewind-first",
    )
    await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:sovereign:operator",
        reason="second hold",
        operation_id="rewind-second",
    )
    await db.execute(
        "UPDATE hold_latches SET active = 1, hold_receipt_id = ?, "
        "reason = ?, actor_id = ?, set_at = ? "
        "WHERE scope = ? AND target_id = ?",
        (
            first.receipt.receipt_id,
            first.receipt.reason,
            first.receipt.actor_id,
            first.receipt.occurred_at,
            "agent",
            "did:agent:kite",
        ),
    )

    with pytest.raises(HoldCorruptStateError, match="terminal authority"):
        await store.release_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:kite",
            actor_id="did:sovereign:operator",
            reason="must not release rewound projection",
            operation_id="rewind-release",
            expected_hold_receipt_id=first.receipt.receipt_id,
        )
    assert await store.get_receipt("rewind-release") is None


@pytest.mark.asyncio
async def test_host_context_reads_hold_store_from_control_database_at_boot(tmp_path):
    """The host boot context, not an agent-local DB, owns the durable latch."""

    path = str(tmp_path / "host-control.db")
    first = await build_host_context(db_path=path)
    try:
        assert first.hold_store is not None
        assert first.hold_store._history_anchor_path == hold_history_anchor_path(path)
        held = await first.hold_store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:boot-held",
            actor_id="did:sovereign:operator",
            reason="remain held through restart",
            operation_id="boot-hold",
        )
    finally:
        if first.session_factory is not None:
            await first.session_factory.close()
        if first.db is not None:
            await first.db.close()

    reopened = await build_host_context(db_path=path)
    try:
        assert reopened.hold_store is not None
        effective = await reopened.hold_store.get_effective(
            "did:agent:boot-held"
        )
        assert effective.agent == held.current
        assert reopened.hold_boot_state == (held.current,)
    finally:
        if reopened.session_factory is not None:
            await reopened.session_factory.close()
        if reopened.db is not None:
            await reopened.db.close()


@pytest.mark.asyncio
async def test_boot_validates_global_history_once_for_all_targets(
    hold_db,
    monkeypatch,
):
    _db, store = hold_db
    for index in range(3):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id=f"did:agent:boot-{index}",
            actor_id="did:sovereign:operator",
            reason="boot validation scaling",
            operation_id=f"boot-validation-{index}",
        )

    validate_anchor = AsyncMock(wraps=store._assert_history_anchor_intact)
    validate_operations = AsyncMock(
        wraps=store._assert_no_orphaned_operation_witnesses
    )
    monkeypatch.setattr(store, "_assert_history_anchor_intact", validate_anchor)
    monkeypatch.setattr(
        store,
        "_assert_no_orphaned_operation_witnesses",
        validate_operations,
    )

    states = await store.read_boot_state()

    assert len(states) == 3
    assert validate_anchor.await_count == 1
    assert validate_operations.await_count == 1


@pytest.mark.asyncio
async def test_boot_invokes_complete_snapshot_validator(hold_db, monkeypatch):
    """The Doctor-shared validator remains a load-bearing boot gate."""

    from kestrel_sovereign.hold import state as state_module

    _db, store = hold_db

    def _reject(_snapshot):
        raise HoldCorruptStateError("complete snapshot validator reached")

    monkeypatch.setattr(state_module, "validate_hold_database_snapshot", _reject)

    with pytest.raises(HoldCorruptStateError, match="validator reached"):
        await store.read_boot_state()


@pytest.mark.asyncio
async def test_boot_rejects_null_target_before_addressing_the_latch(hold_db):
    """A malformed persisted target cannot disappear behind ``str(None)``."""

    db, store = hold_db
    await db.execute("ALTER TABLE hold_latches RENAME TO hold_latches_valid")
    await db.execute(
        "CREATE TABLE hold_latches ("
        "scope TEXT, target_id TEXT, active INTEGER, hold_receipt_id TEXT, "
        "reason TEXT, actor_id TEXT, set_at TEXT, revision INTEGER)"
    )
    await db.execute(
        "INSERT INTO hold_latches VALUES "
        "('agent', NULL, 1, 'missing-authority', 'investigate', "
        "'did:sovereign:operator', '2026-08-31T00:00:00+00:00', 1)"
    )
    await db.execute("DROP TABLE hold_latches_valid")

    with pytest.raises(HoldCorruptStateError, match="missing its identity"):
        await store.read_boot_state()


@pytest.mark.asyncio
async def test_boot_rejects_whitespace_changing_persisted_target(hold_db):
    """Boot cannot normalize a malformed key and silently query another row."""

    db, store = hold_db
    await db.execute(
        "INSERT INTO hold_latches ("
        "scope, target_id, active, hold_receipt_id, reason, actor_id, set_at, revision"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "agent",
            " did:agent:noncanonical ",
            1,
            "missing-authority",
            "inspect malformed target",
            "did:sovereign:operator",
            "2026-08-31T00:00:00+00:00",
            1,
        ),
    )

    with pytest.raises(HoldCorruptStateError, match="noncanonical identity"):
        await store.read_boot_state()


@pytest.mark.asyncio
async def test_boot_rejects_foreign_host_witness_target_as_corruption(hold_db):
    """Persisted host evidence cannot escape through caller-input validation."""

    db, store = hold_db
    await db.execute("PRAGMA ignore_check_constraints = ON")
    try:
        await db.execute(
            "INSERT INTO hold_receipt_witnesses "
            "(scope, target_id, receipt_count) VALUES (?, ?, ?)",
            ("host", "foreign-host", 0),
        )
    finally:
        await db.execute("PRAGMA ignore_check_constraints = OFF")

    with pytest.raises(HoldCorruptStateError, match="foreign host"):
        await store.read_boot_state()


@pytest.mark.asyncio
async def test_read_rejects_duplicate_receipt_count_witnesses(hold_db):
    """A damaged witness table cannot make one conflicting row invisible."""

    db, store = hold_db
    await db.execute(
        "ALTER TABLE hold_receipt_witnesses "
        "RENAME TO hold_receipt_witnesses_valid"
    )
    await db.execute(
        "CREATE TABLE hold_receipt_witnesses ("
        "scope TEXT NOT NULL, target_id TEXT NOT NULL, "
        "receipt_count INTEGER NOT NULL)"
    )
    await db.execute(
        "INSERT INTO hold_receipt_witnesses "
        "(scope, target_id, receipt_count) VALUES (?, ?, ?), (?, ?, ?)",
        (
            "agent",
            "did:agent:duplicate-witness",
            0,
            "agent",
            "did:agent:duplicate-witness",
            999,
        ),
    )
    await db.execute("DROP TABLE hold_receipt_witnesses_valid")

    with pytest.raises(HoldCorruptStateError, match="witness is duplicated"):
        await store.get_hold("agent", "did:agent:duplicate-witness")


@pytest.mark.asyncio
async def test_host_context_uses_configured_postgres_for_durable_hold(
    monkeypatch,
    tmp_path,
):
    """Cloud Hold uses PG without cutting existing host features off SQLite."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.storage.sqla import session as session_module

    events: list[object] = []

    class _DB:
        def __init__(self, backend_type):
            self.backend_type = backend_type

        async def close(self):
            events.append(("db-close", self.backend_type))

    class _InnerFactory:
        engine = object()

        async def close(self):
            events.append("factory-close")

    fake_host_db = _DB("sqlite")
    fake_hold_db = _DB("postgres")
    fake_evidence_db = _DB("postgres")

    async def _sqlite(_cls, path):
        events.append(("sqlite", path))
        return fake_host_db

    async def _ensure_schema(self):
        events.append(("hold-schema", self._db))

    async def _read_boot_state(self):
        events.append(("hold-boot-read", self._db))
        return ()

    pair_id = uuid4()

    async def _initialize(
        primary_dsn,
        evidence_dsn,
        *,
        control_db_path,
        expected_external_pair_id,
    ):
        assert control_db_path == host_path
        assert expected_external_pair_id == pair_id
        events.append(("custody-initialize", primary_dsn, evidence_dsn))
        return fake_hold_db, fake_evidence_db, pair_id

    monkeypatch.setenv("KESTREL_DB_BACKEND", "postgres")
    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://durable/host")
    monkeypatch.setenv(
        "KESTREL_HOLD_EVIDENCE_DATABASE_URL",
        "postgresql://independent/evidence",
    )
    monkeypatch.setenv("KESTREL_DEPLOYMENT_PERSISTENCE", "durable_sovereign")
    monkeypatch.setenv("KESTREL_HOLD_PAIR_ID", str(pair_id))
    monkeypatch.setattr(AsyncDatabase, "sqlite", classmethod(_sqlite))
    monkeypatch.setattr(
        session_module, "make_session_factory", lambda db: _InnerFactory()
    )
    monkeypatch.setattr(HoldStore, "ensure_schema", _ensure_schema)
    monkeypatch.setattr(HoldStore, "read_boot_state", _read_boot_state)
    monkeypatch.setattr(
        "kestrel_sovereign.hold.state.initialize_postgres_hold_databases",
        _initialize,
    )
    monkeypatch.setattr(
        "kestrel_sovereign.hold.state.commit_postgres_hold_pair_custody",
        lambda *_args, **_kwargs: None,
    )

    host_path = tmp_path / "existing-host-features.db"
    ctx = await build_host_context(db_path=str(host_path))

    assert ctx.db is fake_host_db
    assert ctx.hold_db is fake_hold_db
    assert ctx.hold_evidence_db is fake_evidence_db
    assert ctx.hold_store._db is fake_hold_db
    assert ctx.hold_store._evidence_db is fake_evidence_db
    assert ctx.hold_store._initialization_witness_path is None
    assert ctx.hold_store._history_anchor_path is None
    assert events[:4] == [
        ("sqlite", str(host_path)),
        (
            "custody-initialize",
            "postgresql://durable/host",
            "postgresql://independent/evidence",
        ),
        ("hold-schema", fake_hold_db),
        ("hold-boot-read", fake_hold_db),
    ]


@pytest.mark.asyncio
async def test_host_context_refuses_sqlite_to_postgres_hold_backend_switch(
    monkeypatch,
    tmp_path,
):
    """A fresh PostgreSQL pair cannot abandon an active SQLite authority."""

    from kestrel_sovereign.hold import state as hold_state

    database = tmp_path / "host.db"
    first = await build_host_context(db_path=str(database))
    try:
        assert first.hold_store is not None, first.backend_error
        mutation = await first.hold_store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="host",
            actor_id="did:sovereign:operator",
            reason="must not disappear during backend selection",
            operation_id="hold-before-postgres-switch",
        )
        assert mutation.current is not None
    finally:
        await close_host_context_resources(first)

    async def forbidden_initializer(*_args, **_kwargs):
        pytest.fail("PostgreSQL initialization preceded backend custody refusal")

    monkeypatch.setenv("KESTREL_DB_BACKEND", "postgres")
    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://fresh/primary")
    monkeypatch.setenv(
        "KESTREL_HOLD_EVIDENCE_DATABASE_URL",
        "postgresql://fresh/evidence",
    )
    monkeypatch.setattr(
        hold_state,
        "initialize_postgres_hold_databases",
        forbidden_initializer,
    )

    switched = await build_host_context(db_path=str(database))
    try:
        assert switched.hold_store is None
        assert "backend switch" in switched.backend_error
        assert "verified migration" in switched.backend_error
    finally:
        await close_host_context_resources(switched)


@pytest.mark.asyncio
async def test_host_context_refuses_postgres_to_sqlite_hold_backend_switch(
    monkeypatch,
    tmp_path,
):
    """A local empty store cannot replace previously selected PostgreSQL Hold."""

    from kestrel_sovereign.hold.state import claim_hold_backend_custody

    database = tmp_path / "host.db"
    claim_hold_backend_custody(
        database,
        "postgres",
        postgres_pair_id=uuid4(),
        postgres_primary_cluster_identity="primary-cluster",
        postgres_evidence_cluster_identity="evidence-cluster",
    )
    monkeypatch.setenv("KESTREL_DB_BACKEND", "sqlite")
    monkeypatch.delenv("KESTREL_HOLD_BACKEND", raising=False)
    monkeypatch.delenv("KESTREL_DATABASE_URL", raising=False)
    monkeypatch.delenv("KESTREL_HOLD_EVIDENCE_DATABASE_URL", raising=False)

    switched = await build_host_context(db_path=str(database))
    try:
        assert switched.hold_store is None
        assert "backend switch" in switched.backend_error
        assert "verified migration" in switched.backend_error
    finally:
        await close_host_context_resources(switched)


@pytest.mark.skipif(os.name == "nt", reason="POSIX publication interleaving")
def test_identical_custody_claim_waits_for_in_progress_publication(
    monkeypatch,
    tmp_path,
):
    """A sibling boot must not classify its peer's partial write as corrupt."""

    from kestrel_sovereign.hold import state as hold_state

    path = tmp_path / "shared-custody-witness"
    expected = b"shared-custody-payload\n"
    first_write_entered = threading.Event()
    release_first_write = threading.Event()
    second_started = threading.Event()
    second_done = threading.Event()
    first_thread_id: list[int] = []
    outcomes: list[tuple[str, BaseException | None]] = []
    real_write = hold_state.os.write

    def pause_first_write(descriptor, payload):
        if (
            first_thread_id
            and threading.get_ident() == first_thread_id[0]
            and not first_write_entered.is_set()
        ):
            first_write_entered.set()
            assert release_first_write.wait(5)
        return real_write(descriptor, payload)

    monkeypatch.setattr(hold_state.os, "write", pause_first_write)

    def claim(label: str) -> None:
        if label == "first":
            first_thread_id.append(threading.get_ident())
        else:
            second_started.set()
        failure = None
        try:
            hold_state._claim_exact_hold_custody_file(
                path,
                expected,
                label="shared Hold custody witness",
                max_bytes=128,
            )
        except BaseException as exc:  # captured for the parent test thread
            failure = exc
        outcomes.append((label, failure))
        if label == "second":
            second_done.set()

    first = threading.Thread(target=claim, args=("first",), daemon=True)
    second = threading.Thread(target=claim, args=("second",), daemon=True)
    first.start()
    assert first_write_entered.wait(5)
    second.start()
    assert second_started.wait(5)
    assert not second_done.wait(0.1)
    release_first_write.set()
    first.join(5)
    second.join(5)

    assert not first.is_alive()
    assert not second.is_alive()
    assert dict(outcomes) == {"first": None, "second": None}
    assert path.read_bytes() == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("survivor", ["initialization", "history", "schema"])
async def test_postgres_claim_refuses_surviving_sqlite_custody_evidence(
    tmp_path,
    survivor,
):
    """Losing newer selectors cannot erase older SQLite authority evidence."""

    from kestrel_sovereign.hold.state import (
        claim_hold_backend_custody,
        hold_backend_binding_path,
        hold_sqlite_custody_marker_path,
    )

    database = tmp_path / "host.db"
    first = await build_host_context(db_path=str(database))
    assert first.hold_store is not None, first.backend_error
    await first.hold_store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="host",
        actor_id="did:sovereign:operator",
        reason="surviving SQLite evidence remains authoritative",
        operation_id=f"sqlite-survivor-{survivor}",
    )
    await close_host_context_resources(first)

    initialization = hold_initialization_witness_path(database)
    history = hold_history_anchor_path(database)
    binding = hold_backend_binding_path(database)
    marker = hold_sqlite_custody_marker_path(database)
    binding.unlink()
    marker.unlink()
    if survivor != "initialization":
        initialization.unlink()
    if survivor != "history":
        history.unlink()
    if survivor != "schema":
        database.unlink()

    with pytest.raises(HoldCorruptStateError, match="existing SQLite custody"):
        claim_hold_backend_custody(
            database,
            "postgres",
            postgres_pair_id=uuid4(),
            postgres_primary_cluster_identity="primary-cluster",
            postgres_evidence_cluster_identity="evidence-cluster",
        )

    assert not binding.exists()


def test_backend_validation_does_not_create_stopped_wal_sidecars(tmp_path):
    """A read-only backend probe cannot make a stopped database look live."""

    from kestrel_sovereign.hold.state import validate_hold_backend_custody

    database = tmp_path / "stopped-wal.db"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("CREATE TABLE ordinary_host_state(value TEXT)")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    _assert_original_sqlite_closed(connection)
    sidecars = (Path(f"{database}-wal"), Path(f"{database}-shm"))
    for sidecar in sidecars:
        sidecar.unlink(missing_ok=True)

    assert validate_hold_backend_custody(database, "postgres") is False
    assert not any(sidecar.exists() for sidecar in sidecars)


def _assert_original_sqlite_closed(connection):
    """Check the actual allocated handle, closing even a deliberately RED case."""
    try:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")
    finally:
        connection.close()


def test_backend_validation_rejects_insecure_binding_without_hardening_it(
    tmp_path,
):
    """Doctor-style validation reports insecure custody and changes no mode."""

    from kestrel_sovereign.hold.state import (
        claim_hold_backend_custody,
        hold_backend_binding_path,
        validate_hold_backend_custody,
    )

    database = tmp_path / "host.db"
    claim_hold_backend_custody(database, "sqlite")
    binding = hold_backend_binding_path(database)
    if os.name != "nt":
        binding.chmod(0o644)

        with pytest.raises(HoldCorruptStateError, match="mode 0600"):
            validate_hold_backend_custody(database, "sqlite")

        assert binding.stat().st_mode & 0o777 == 0o644
    else:
        assert validate_hold_backend_custody(database, "sqlite") is True


@pytest.mark.asyncio
async def test_postgres_without_dsn_uses_runtime_sqlite_fallback(
    monkeypatch,
    tmp_path,
):
    """Hold selects the same effective backend as the agent runtime."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.storage.sqla import session as session_module

    events: list[object] = []

    class _DB:
        backend_type = "sqlite"

        async def close(self):
            events.append("db-close")

    class _InnerFactory:
        engine = object()

        async def close(self):
            events.append("factory-close")

    fake_db = _DB()

    async def _sqlite(_cls, path):
        events.append(("sqlite", path))
        return fake_db

    async def _postgres_hold_initializer(
        _primary_dsn,
        _evidence_dsn,
        *,
        control_db_path,
    ):
        raise AssertionError("runtime fallback must not open PostgreSQL")

    async def _ensure_schema(self):
        events.append(("hold-schema", self._db))

    async def _read_boot_state(self):
        return ()

    monkeypatch.setenv("KESTREL_DB_BACKEND", "postgres")
    monkeypatch.delenv("KESTREL_DATABASE_URL", raising=False)
    monkeypatch.setattr(AsyncDatabase, "sqlite", classmethod(_sqlite))
    monkeypatch.setattr(
        "kestrel_sovereign.hold.state.initialize_postgres_hold_databases",
        _postgres_hold_initializer,
    )
    monkeypatch.setattr(
        session_module, "make_session_factory", lambda _db: _InnerFactory()
    )
    monkeypatch.setattr(HoldStore, "ensure_schema", _ensure_schema)
    monkeypatch.setattr(HoldStore, "read_boot_state", _read_boot_state)

    path = tmp_path / "sqlite-fallback.db"
    ctx = await build_host_context(db_path=str(path))

    assert ctx.db is fake_db
    assert ctx.hold_db is fake_db
    assert ctx.hold_store is not None
    assert events == [
        ("sqlite", str(path)),
        ("hold-schema", fake_db),
    ]


@pytest.mark.asyncio
async def test_postgres_hold_without_independent_evidence_fails_closed_at_boot(
    monkeypatch,
    tmp_path,
):
    """A missing rollback witness is named before any host storage is opened."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.storage.sqla import session as session_module

    events: list[str] = []

    class _DB:
        backend_type = "sqlite"

        async def close(self):
            events.append("db-close")

    class _InnerFactory:
        engine = object()

        async def close(self):
            events.append("factory-close")

    async def _sqlite(_cls, _path):
        events.append("db-open")
        return _DB()

    def _make_session_factory(_db):
        events.append("factory-open")
        return _InnerFactory()

    async def _postgres_hold_initializer(
        _primary_dsn,
        _evidence_dsn,
        *,
        control_db_path,
    ):
        raise AssertionError("missing evidence config must fail before PG opens")

    monkeypatch.setenv("KESTREL_DB_BACKEND", "postgres")
    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://durable/host")
    monkeypatch.delenv("KESTREL_HOLD_EVIDENCE_DATABASE_URL", raising=False)
    monkeypatch.setattr(AsyncDatabase, "sqlite", classmethod(_sqlite))
    monkeypatch.setattr(
        "kestrel_sovereign.hold.state.initialize_postgres_hold_databases",
        _postgres_hold_initializer,
    )
    monkeypatch.setattr(
        session_module,
        "make_session_factory",
        _make_session_factory,
    )

    database = tmp_path / "host.db"
    context = await build_host_context(db_path=str(database))

    assert context.db is None
    assert context.hold_store is None
    assert "KESTREL_HOLD_EVIDENCE_DATABASE_URL is required" in context.backend_error
    assert events == []
    assert not database.exists()


@pytest.mark.asyncio
async def test_postgres_custody_preflight_failure_precedes_schema_initialization(
    monkeypatch,
    tmp_path,
):
    """A wrong-role database is never handed to the schema-writing factory."""

    from kestrel_sovereign.storage.sqla import session as session_module

    events: list[str] = []

    class _DB:
        backend_type = "sqlite"

        async def close(self):
            events.append("db-close")

    class _InnerFactory:
        engine = object()

        async def close(self):
            events.append("factory-close")

    async def _sqlite(_cls, _path):
        return _DB()

    async def _reject_custody(
        _primary_dsn,
        _evidence_dsn,
        *,
        control_db_path,
    ):
        events.append("custody-preflight")
        raise HoldStateError("wrong durable custody role")

    monkeypatch.setenv("KESTREL_DB_BACKEND", "postgres")
    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://durable/host")
    monkeypatch.setenv(
        "KESTREL_HOLD_EVIDENCE_DATABASE_URL",
        "postgresql://independent/evidence",
    )
    monkeypatch.setattr(AsyncDatabase, "sqlite", classmethod(_sqlite))
    monkeypatch.setattr(
        session_module,
        "make_session_factory",
        lambda _db: _InnerFactory(),
    )
    monkeypatch.setattr(
        "kestrel_sovereign.hold.state.initialize_postgres_hold_databases",
        _reject_custody,
    )

    context = await build_host_context(db_path=str(tmp_path / "host.db"))

    assert context.hold_store is None
    assert "wrong durable custody role" in context.backend_error
    assert events == ["custody-preflight", "factory-close", "db-close"]


@pytest.mark.asyncio
async def test_postgres_initialization_witness_uses_durable_runtime_metadata(
    tmp_path,
):
    """A fresh Cloud Run instance reads a separately-custodied PG witness."""

    db = await AsyncDatabase.sqlite(str(tmp_path / "postgres-primary-facade.db"))
    evidence = await AsyncDatabase.sqlite(
        str(tmp_path / "postgres-evidence-facade.db")
    )

    class _PostgresWitnessFacade:
        backend_type = "postgres"

        def __init__(self, inner):
            self._inner = inner

        async def fetchall(self, query, params=()):
            return await self._inner.fetchall(query, params)

        async def execute(self, query, params=()):
            return await self._inner.execute(query, params)

    try:
        primary = _PostgresWitnessFacade(db)
        evidence_store = _PostgresWitnessFacade(evidence)
        first = HoldStore(primary, evidence_db=evidence_store)
        assert first._initialization_witness_path is None
        assert await first._read_initialization_witness() is False
        await first._write_initialization_witness()

        restarted = HoldStore(primary, evidence_db=evidence_store)
        assert await restarted._read_initialization_witness() is True
        await _create_legacy_hold_tables(db)
        await _create_hold_schema_migrations(db)
        await first._write_history_anchor()
        assert await restarted._read_history_anchor() == (
            await first._current_history_anchor_payload()
        )
    finally:
        await db.close()
        await evidence.close()


def test_postgres_hold_refuses_evidence_in_the_primary_rollback_domain() -> None:
    """The database being protected cannot also supply its rollback witness."""

    with pytest.raises(HoldStateError, match="independent.*evidence"):
        HoldStore(SimpleNamespace(backend_type="postgres"))


@pytest.mark.asyncio
async def test_postgres_factory_closes_pool_when_core_schema_init_fails(
    monkeypatch,
):
    """A factory failure cannot hide its newly connected pool from cleanup."""

    from kestrel_sovereign.storage import async_database as database_module
    from kestrel_sovereign.storage.db import postgres as postgres_module

    events: list[str] = []

    class _Backend:
        backend_type = "postgres"

        async def connect(self):
            events.append("connect")

        async def close(self):
            events.append("close")

    async def _fail_schema(_self):
        events.append("schema")
        raise RuntimeError("core schema failed")

    monkeypatch.setattr(
        postgres_module,
        "PostgresBackend",
        lambda **_kwargs: _Backend(),
    )
    monkeypatch.setattr(AsyncDatabase, "_init_schema", _fail_schema)

    with pytest.raises(RuntimeError, match="core schema failed"):
        await database_module.AsyncDatabase.postgres("postgresql://durable/host")

    assert events == ["connect", "schema", "close"]


@pytest.mark.asyncio
async def test_connected_backend_exits_schema_guard_before_failure_close(
    monkeypatch,
):
    """Unlock the bootstrap session before closing all backend-owned pools."""

    events: list[str] = []

    class _Backend:
        backend_type = "postgres"

        async def close(self):
            events.append("close")

    @asynccontextmanager
    async def initialization_guard():
        events.append("lock")
        try:
            yield
        finally:
            events.append("unlock")

    async def _fail_schema(_self):
        events.append("schema")
        raise RuntimeError("core schema failed")

    monkeypatch.setattr(AsyncDatabase, "_init_schema", _fail_schema)

    with pytest.raises(RuntimeError, match="core schema failed"):
        await AsyncDatabase.from_connected_backend(
            _Backend(),
            initialization_guard=initialization_guard(),
        )

    assert events == ["lock", "schema", "unlock", "close"]


@pytest.mark.asyncio
async def test_postgres_factory_forwards_explicit_pool_budget(monkeypatch):
    """Special-purpose stores can reserve only their justified connections."""

    from kestrel_sovereign.storage.db import postgres as postgres_module

    constructor_args: dict[str, object] = {}

    class _Backend:
        backend_type = "postgres"

        async def connect(self):
            return None

        async def close(self):
            return None

    def _backend(**kwargs):
        constructor_args.update(kwargs)
        return _Backend()

    async def _init_schema(_self):
        return None

    monkeypatch.setattr(postgres_module, "PostgresBackend", _backend)
    monkeypatch.setattr(AsyncDatabase, "_init_schema", _init_schema)

    db = await AsyncDatabase.postgres(
        "postgresql://durable/hold",
        min_pool_size=1,
        max_pool_size=1,
    )
    await db.close()

    assert constructor_args == {
        "dsn": "postgresql://durable/hold",
        "min_pool_size": 1,
        "max_pool_size": 1,
    }


@pytest.mark.asyncio
async def test_database_factory_preserves_both_errors_and_marks_uncertain_cleanup(
    monkeypatch,
):
    """Both defects remain inspectable; failed close never claims retirement."""

    from kestrel_sovereign.storage import async_database as database_module
    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.storage.db import postgres as postgres_module
    from kestrel_sovereign.execution_custody import _explicit_control_chain

    primary = RuntimeError("primary schema failure")
    cleanup = RuntimeError("cleanup failed")

    class _Backend:
        backend_type = "postgres"

        async def connect(self):
            return None

        async def close(self):
            raise cleanup

    async def _fail_schema(_self):
        raise primary

    backend = _Backend()
    monkeypatch.setattr(
        postgres_module,
        "PostgresBackend",
        lambda **_kwargs: backend,
    )
    monkeypatch.setattr(AsyncDatabase, "_init_schema", _fail_schema)

    with pytest.raises(database_module.DatabaseInitializationCleanupError) as failure:
        await database_module.AsyncDatabase.postgres("postgresql://durable/host")

    assert failure.value.initialization_error is primary
    assert failure.value.cleanup_error is cleanup
    # Retirement now retains its SAME recovery owner and the full finite
    # carrier, not just the last cleanup exception as the public cause.
    assert isinstance(failure.value.__cause__, database_module.DatabaseRetirementError)
    assert failure.value.__cause__.retirement_owner is failure.value.retirement_owner
    assert failure.value.retirement_owner.backend is backend
    chain = tuple(_explicit_control_chain(failure.value))
    assert primary in chain and cleanup in chain


@pytest.mark.asyncio
async def test_cancelled_host_context_bootstrap_closes_partial_resources(
    monkeypatch,
    tmp_path,
):
    """Cancellation before context handoff cannot strand either database."""

    from kestrel_sovereign.storage.sqla import session as session_module

    events: list[object] = []
    schema_entered = asyncio.Event()
    factory_close_started = asyncio.Event()
    release_factory_close = asyncio.Event()

    class _DB:
        def __init__(self, backend_type):
            self.backend_type = backend_type

        async def close(self):
            events.append(("db-close", self.backend_type))

    class _InnerFactory:
        engine = object()

        async def close(self):
            events.append("factory-close-started")
            factory_close_started.set()
            await release_factory_close.wait()
            events.append("factory-close-finished")

    fake_host_db = _DB("sqlite")
    fake_hold_db = _DB("postgres")
    fake_evidence_db = _DB("postgres")

    async def _sqlite(_cls, _path):
        return fake_host_db

    async def _initialize(
        _primary_dsn,
        _evidence_dsn,
        *,
        control_db_path,
    ):
        return fake_hold_db, fake_evidence_db, uuid4()

    async def _ensure_schema(_self):
        schema_entered.set()
        await asyncio.Event().wait()

    monkeypatch.setenv("KESTREL_DB_BACKEND", "postgres")
    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://durable/host")
    monkeypatch.setenv(
        "KESTREL_HOLD_EVIDENCE_DATABASE_URL",
        "postgresql://independent/evidence",
    )
    monkeypatch.setattr(AsyncDatabase, "sqlite", classmethod(_sqlite))
    monkeypatch.setattr(
        session_module, "make_session_factory", lambda _db: _InnerFactory()
    )
    monkeypatch.setattr(HoldStore, "ensure_schema", _ensure_schema)
    monkeypatch.setattr(
        "kestrel_sovereign.hold.state.initialize_postgres_hold_databases",
        _initialize,
    )

    bootstrap = asyncio.create_task(
        build_host_context(db_path=str(tmp_path / "host.db"))
    )
    await schema_entered.wait()
    bootstrap.cancel()
    await factory_close_started.wait()
    bootstrap.cancel()
    release_factory_close.set()

    with pytest.raises(asyncio.CancelledError):
        await bootstrap

    assert events == [
        "factory-close-started",
        "factory-close-finished",
        ("db-close", "postgres"),
        ("db-close", "postgres"),
        ("db-close", "sqlite"),
    ]


@pytest.mark.asyncio
async def test_cancel_during_failed_host_bootstrap_cleanup_propagates(
    monkeypatch,
    tmp_path,
):
    """An opening error cannot turn later shutdown into a degraded context."""

    from kestrel_sovereign.storage.sqla import session as session_module

    events: list[object] = []
    factory_close_started = asyncio.Event()
    release_factory_close = asyncio.Event()

    class _DB:
        def __init__(self, backend_type):
            self.backend_type = backend_type

        async def close(self):
            events.append(("db-close", self.backend_type))

    class _InnerFactory:
        engine = object()

        async def close(self):
            events.append("factory-close-started")
            factory_close_started.set()
            await release_factory_close.wait()
            events.append("factory-close-finished")

    fake_host_db = _DB("sqlite")
    fake_hold_db = _DB("postgres")
    fake_evidence_db = _DB("postgres")

    async def _sqlite(_cls, _path):
        return fake_host_db

    async def _initialize(
        _primary_dsn,
        _evidence_dsn,
        *,
        control_db_path,
    ):
        return fake_hold_db, fake_evidence_db, uuid4()

    async def _fail_schema(_self):
        raise RuntimeError("schema opening failed")

    monkeypatch.setenv("KESTREL_DB_BACKEND", "postgres")
    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://durable/host")
    monkeypatch.setenv(
        "KESTREL_HOLD_EVIDENCE_DATABASE_URL",
        "postgresql://independent/evidence",
    )
    monkeypatch.setattr(AsyncDatabase, "sqlite", classmethod(_sqlite))
    monkeypatch.setattr(
        session_module,
        "make_session_factory",
        lambda _db: _InnerFactory(),
    )
    monkeypatch.setattr(HoldStore, "ensure_schema", _fail_schema)
    monkeypatch.setattr(
        "kestrel_sovereign.hold.state.initialize_postgres_hold_databases",
        _initialize,
    )

    bootstrap = asyncio.create_task(
        build_host_context(db_path=str(tmp_path / "host.db"))
    )
    await factory_close_started.wait()
    bootstrap.cancel()
    release_factory_close.set()

    with pytest.raises(asyncio.CancelledError):
        await bootstrap

    assert events == [
        "factory-close-started",
        "factory-close-finished",
        ("db-close", "postgres"),
        ("db-close", "postgres"),
        ("db-close", "sqlite"),
    ]


@pytest.mark.asyncio
async def test_receipt_lookup_rejects_missing_authority_history(hold_db):
    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:receipt-history",
        actor_id="did:sovereign:operator",
        reason="inspect authority",
        operation_id="receipt-authority-hold",
    )
    released = await store.release_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:receipt-history",
        actor_id="did:sovereign:operator",
        reason="inspect release",
        operation_id="receipt-authority-release",
        expected_hold_receipt_id=held.receipt.receipt_id,
    )
    assert released.receipt.disposition is HoldDisposition.APPLIED
    await db.execute(
        "DELETE FROM hold_receipts WHERE operation_id = ?",
        ("receipt-authority-hold",),
    )

    with pytest.raises(HoldCorruptStateError, match="missing authority"):
        await store.get_receipt("receipt-authority-release")


@pytest.mark.asyncio
@pytest.mark.parametrize("disposition", ["already_in_state", "refused_stale"])
async def test_non_applied_receipt_rejects_missing_referenced_authority(
    hold_db,
    disposition,
):
    """Audit-only outcomes cannot survive deletion of their authority proof."""

    db, store = hold_db
    first = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:non-applied-history",
        actor_id="did:sovereign:operator",
        reason="first hold",
        operation_id=f"{disposition}-first",
    )
    if disposition == "already_in_state":
        non_applied = await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:non-applied-history",
            actor_id="did:sovereign:operator",
            reason="first hold",
            operation_id="already-in-state-receipt",
        )
    else:
        second = await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:non-applied-history",
            actor_id="did:sovereign:operator",
            reason="replacement hold",
            operation_id="refused-stale-second",
        )
        non_applied = await store.release_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:non-applied-history",
            actor_id="did:sovereign:operator",
            reason="stale release",
            operation_id="refused-stale-receipt",
            expected_hold_receipt_id=first.receipt.receipt_id,
        )
        assert non_applied.current == second.current
    assert non_applied.receipt.disposition.value == disposition

    await db.execute(
        "DELETE FROM hold_receipts WHERE disposition = 'applied'"
    )
    await db.execute(
        "UPDATE hold_latches SET active = 0, hold_receipt_id = '', "
        "reason = '', actor_id = '', set_at = '' "
        "WHERE scope = ? AND target_id = ?",
        ("agent", "did:agent:non-applied-history"),
    )

    with pytest.raises(HoldCorruptStateError, match="missing authority"):
        await store.get_receipt(non_applied.receipt.operation_id)


@pytest.mark.asyncio
async def test_operation_replay_is_exact_and_conflicting_reuse_fails(hold_db):
    _db, store = hold_db
    first = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:one",
        actor_id="did:sovereign:operator",
        reason="inspect",
        operation_id="same-operation",
    )
    replay = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:one",
        actor_id="did:sovereign:operator",
        reason="inspect",
        operation_id="same-operation",
    )
    assert replay.receipt == first.receipt
    assert replay.current == first.current

    with pytest.raises(HoldIdempotencyConflict):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:two",
            actor_id="did:sovereign:operator",
            reason="inspect",
            operation_id="same-operation",
        )


@pytest.mark.asyncio
async def test_legacy_receipts_gain_witnesses_once_before_marker(tmp_path):
    db = await AsyncDatabase.sqlite(str(tmp_path / "legacy-witness-upgrade.db"))
    await _create_legacy_hold_tables(db)
    receipt_id = "legacy-upgrade-receipt"
    target_id = "did:agent:legacy-upgrade"
    occurred_at = "2026-08-28T00:00:00+00:00"
    await db.execute(
        "INSERT INTO hold_receipts ("
        "receipt_id, operation_id, action, disposition, scope, target_id, "
        "reason, actor_id, occurred_at, resulting_hold_receipt_id"
        ") VALUES (?, ?, 'hold', 'applied', 'agent', ?, ?, ?, ?, ?)",
        (
            receipt_id,
            "legacy-upgrade-operation",
            target_id,
            "legacy import",
            "did:sovereign:operator",
            occurred_at,
            receipt_id,
        ),
    )
    await db.execute(
        "INSERT INTO hold_latches ("
        "scope, target_id, active, hold_receipt_id, reason, actor_id, "
        "set_at, revision"
        ") VALUES ('agent', ?, 1, ?, ?, ?, ?, 1)",
        (
            target_id,
            receipt_id,
            "legacy import",
            "did:sovereign:operator",
            occurred_at,
        ),
    )
    store = HoldStore(db)
    try:
        await store.ensure_schema()

        effective = await store.get_effective(target_id)
        receipt = await store.get_receipt("legacy-upgrade-operation")
        marker = await db.fetchone(
            "SELECT 1 FROM hold_schema_migrations "
            "WHERE name = 'hold_state_witness_ledgers_v1'"
        )

        assert effective.held is True
        assert effective.agent is not None
        assert effective.agent.hold_receipt_id == receipt_id
        assert receipt is not None and receipt.receipt_id == receipt_id
        assert marker is not None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_legacy_duplicate_operation_ids_are_rejected_during_backfill(
    tmp_path,
):
    """Migration cannot bind one operation witness to two legacy receipts."""

    db = await AsyncDatabase.sqlite(str(tmp_path / "duplicate-backfill.db"))
    await _create_legacy_hold_tables(db)
    for suffix in ("one", "two"):
        await db.execute(
            "INSERT INTO hold_receipts ("
            "receipt_id, operation_id, action, disposition, scope, target_id, "
            "reason, actor_id, occurred_at, resulting_hold_receipt_id"
            ") VALUES (?, 'duplicate-before-backfill', 'hold', 'applied', "
            "'agent', ?, 'legacy', 'did:sovereign:operator', "
            "'2026-08-28T00:00:00+00:00', ?)",
            (
                f"legacy-duplicate-{suffix}",
                f"did:agent:legacy-{suffix}",
                f"legacy-duplicate-{suffix}",
            ),
        )
    try:
        with pytest.raises(HoldCorruptStateError, match="duplicate operation"):
            await HoldStore(db).ensure_schema()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_legacy_duplicate_operation_ids_fail_closed(tmp_path):
    """Runtime reads cannot trust a UNIQUE constraint an old table may lack."""

    db = await AsyncDatabase.sqlite(str(tmp_path / "legacy-duplicate-operation.db"))
    await _create_legacy_hold_tables(db)
    store = HoldStore(db)
    await store.ensure_schema()
    try:
        # Model an out-of-band constraint loss after the migration proved and
        # published a usable schema. Runtime validation remains a second line
        # of defence rather than relying on the repaired index forever. The
        # v3 migration rebuilt the table with an inline UNIQUE (#3168), so the
        # loss is a table without it, not only a dropped named index.
        await db.execute("DROP INDEX idx_hold_receipts_operation_id_unique")
        await db.execute(
            "CREATE TABLE hold_receipts_loose AS SELECT * FROM hold_receipts"
        )
        await db.execute("DROP TABLE hold_receipts")
        await db.execute("ALTER TABLE hold_receipts_loose RENAME TO hold_receipts")
        for suffix in ("one", "two"):
            receipt_id = f"duplicate-operation-receipt-{suffix}"
            target_id = f"did:agent:{suffix}"
            await db.execute(
                "INSERT INTO hold_receipts ("
                "receipt_id, operation_id, action, disposition, scope, "
                "target_id, reason, actor_id, occurred_at, "
                "resulting_hold_receipt_id"
                ") VALUES (?, ?, 'hold', 'applied', 'agent', ?, ?, ?, ?, ?)",
                (
                    receipt_id,
                    "duplicate-operation",
                    target_id,
                    "legacy import",
                    "did:sovereign:operator",
                    "2026-08-28T00:00:00+00:00",
                    receipt_id,
                ),
            )
            await db.execute(
                "INSERT INTO hold_latches ("
                "scope, target_id, active, hold_receipt_id, reason, actor_id, "
                "set_at, revision"
                ") VALUES ('agent', ?, 1, ?, ?, ?, ?, 1)",
                (
                    target_id,
                    receipt_id,
                    "legacy import",
                    "did:sovereign:operator",
                    "2026-08-28T00:00:00+00:00",
                ),
            )

        with pytest.raises(HoldCorruptStateError, match="duplicate operation"):
            await store.get_receipt("duplicate-operation")
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_fractional_latch_revision_fails_closed(hold_db):
    """SQLite integer affinity cannot turn 1.9 into a valid revision one."""

    db, store = hold_db
    await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:fractional-revision",
        actor_id="did:sovereign:operator",
        reason="inspect revision",
        operation_id="fractional-revision-hold",
    )
    await db.execute(
        "UPDATE hold_latches SET revision = ? "
        "WHERE scope = 'agent' AND target_id = ?",
        (1.9, "did:agent:fractional-revision"),
    )

    with pytest.raises(HoldCorruptStateError, match="revision"):
        await store.get_hold("agent", "did:agent:fractional-revision")


@pytest.mark.asyncio
async def test_fractional_latch_active_flag_fails_closed(tmp_path):
    """Legacy tables cannot truncate a fractional flag into active state."""

    db = await AsyncDatabase.sqlite(str(tmp_path / "legacy-fractional-active.db"))
    await db.execute(
        "CREATE TABLE hold_latches ("
        "scope TEXT NOT NULL, target_id TEXT NOT NULL, active INTEGER NOT NULL, "
        "hold_receipt_id TEXT NOT NULL, reason TEXT NOT NULL, "
        "actor_id TEXT NOT NULL, set_at TEXT NOT NULL, revision INTEGER NOT NULL, "
        "PRIMARY KEY (scope, target_id))"
    )
    store = HoldStore(db)
    await store.ensure_schema()
    await db.execute(
        "INSERT INTO hold_latches VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "agent",
            "did:agent:fractional-active",
            1.5,
            "receipt",
            "inspect active flag",
            "did:sovereign:operator",
            "2026-08-28T00:00:00+00:00",
            1,
        ),
    )
    try:
        with pytest.raises(HoldCorruptStateError, match="active flag"):
            await store.get_hold("agent", "did:agent:fractional-active")
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_repeated_semantic_hold_is_receipted_without_replacing_latch(hold_db):
    _db, store = hold_db
    first = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:sovereign:operator",
        reason="investigate",
        operation_id="hold-once",
    )
    second = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:sovereign:operator",
        reason="investigate",
        operation_id="hold-twice",
    )

    assert second.receipt.disposition is HoldDisposition.ALREADY_IN_STATE
    assert second.receipt.receipt_id != first.receipt.receipt_id
    assert second.receipt.resulting_hold_receipt_id == first.receipt.receipt_id
    assert second.current == first.current


@pytest.mark.asyncio
async def test_mutated_receipt_content_cannot_reopen_an_operation_id(hold_db):
    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:mutated-receipt",
        actor_id="did:sovereign:operator",
        reason="inspect",
        operation_id="immutable-hold-operation",
    )
    await store.release_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:mutated-receipt",
        actor_id="did:sovereign:operator",
        reason="clear",
        operation_id="immutable-release-operation",
        expected_hold_receipt_id=held.receipt.receipt_id,
    )
    await db.execute(
        "UPDATE hold_receipts SET operation_id = ? WHERE operation_id = ?",
        ("tampered-operation", "immutable-hold-operation"),
    )

    with pytest.raises(HoldCorruptStateError, match="content witness"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:mutated-receipt",
            actor_id="did:sovereign:operator",
            reason="inspect",
            operation_id="immutable-hold-operation",
        )


@pytest.mark.asyncio
async def test_deleted_receipt_operation_id_cannot_be_rebound_to_other_target(
    hold_db,
):
    """A global operation tombstone survives loss of its receipt row."""

    db, store = hold_db
    original = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:original-operation-owner",
        actor_id="did:sovereign:operator",
        reason="first use",
        operation_id="globally-retired-operation",
    )
    await db.execute(
        "DELETE FROM hold_receipts WHERE receipt_id = ?",
        (original.receipt.receipt_id,),
    )

    with pytest.raises(HoldCorruptStateError, match="missing receipt"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:attempted-new-owner",
            actor_id="did:sovereign:operator",
            reason="second use",
            operation_id="globally-retired-operation",
        )

    assert (
        await db.fetchone(
            "SELECT operation_id FROM hold_receipts WHERE target_id = ?",
            ("did:agent:attempted-new-owner",),
        )
        is None
    )


@pytest.mark.asyncio
async def test_orphaned_operation_witness_fails_closed_on_read_and_restart(hold_db):
    """A surviving append-only tombstone proves deleted Hold history existed."""

    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:orphaned-operation",
        actor_id="did:sovereign:operator",
        reason="evidence must survive",
        operation_id="orphaned-operation-witness",
    )
    await db.execute(
        "DELETE FROM hold_latches WHERE scope = ? AND target_id = ?",
        (held.receipt.scope.value, held.receipt.target_id),
    )
    await db.execute(
        "DELETE FROM hold_receipts WHERE receipt_id = ?",
        (held.receipt.receipt_id,),
    )
    await db.execute(
        "DELETE FROM hold_receipt_witnesses WHERE scope = ? AND target_id = ?",
        (held.receipt.scope.value, held.receipt.target_id),
    )
    await db.execute(
        "DELETE FROM hold_receipt_content_witnesses WHERE receipt_id = ?",
        (held.receipt.receipt_id,),
    )

    with pytest.raises(HoldCorruptStateError, match="missing receipt"):
        await store.get_hold("agent", held.receipt.target_id)
    with pytest.raises(HoldCorruptStateError, match="missing receipt"):
        await store.ensure_schema()


@pytest.mark.asyncio
async def test_absent_receipt_lookup_rejects_any_global_orphaned_tombstone(hold_db):
    """An unrelated absence cannot certify a globally corrupt operation ledger."""

    db, store = hold_db
    await db.execute(
        "INSERT INTO hold_operation_witnesses (operation_id, receipt_id) "
        "VALUES (?, ?)",
        ("orphaned-operation", "missing-receipt"),
    )

    with pytest.raises(HoldCorruptStateError, match="missing receipt"):
        await store.get_receipt("different-absent-operation")


@pytest.mark.asyncio
async def test_every_global_read_rejects_receipt_missing_operation_witness(hold_db):
    """Runtime reads cannot certify history after a required witness is lost."""

    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:missing-operation-witness",
        actor_id="did:sovereign:operator",
        reason="witness must remain durable",
        operation_id="operation-that-loses-witness",
    )
    await db.execute(
        "DELETE FROM hold_operation_witnesses WHERE operation_id = ?",
        (held.receipt.operation_id,),
    )

    with pytest.raises(HoldCorruptStateError, match="missing an operation witness"):
        await store.get_hold(held.receipt.scope, held.receipt.target_id)
    with pytest.raises(HoldCorruptStateError, match="missing an operation witness"):
        await store.read_boot_state()
    with pytest.raises(HoldCorruptStateError, match="missing an operation witness"):
        await store.get_receipt("different-absent-operation")


@pytest.mark.asyncio
async def test_every_global_read_rejects_duplicate_operation_witness(hold_db):
    """A damaged legacy key cannot make boot accept ambiguous evidence."""

    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:duplicate-operation-witness",
        actor_id="did:sovereign:operator",
        reason="witness identity must remain unique",
        operation_id="operation-with-duplicate-witness",
    )
    await db.execute(
        "ALTER TABLE hold_operation_witnesses "
        "RENAME TO hold_operation_witnesses_valid"
    )
    await db.execute(
        "CREATE TABLE hold_operation_witnesses ("
        "operation_id TEXT NOT NULL, receipt_id TEXT NOT NULL)"
    )
    await db.execute(
        "INSERT INTO hold_operation_witnesses "
        "SELECT operation_id, receipt_id FROM hold_operation_witnesses_valid"
    )
    await db.execute(
        "INSERT INTO hold_operation_witnesses "
        "SELECT operation_id, receipt_id FROM hold_operation_witnesses_valid"
    )
    await db.execute("DROP TABLE hold_operation_witnesses_valid")

    with pytest.raises(
        HoldCorruptStateError,
        match="cannot enforce its required unique key",
    ):
        await store.ensure_schema()

    readers = (
        store.read_boot_state,
        lambda: store.get_hold(held.receipt.scope, held.receipt.target_id),
    )
    for reader in readers:
        with pytest.raises(
            HoldCorruptStateError,
            match="duplicate operation identity",
        ):
            await reader()


@pytest.mark.asyncio
async def test_boot_discovers_target_retained_only_by_content_and_count_witnesses(
    hold_db,
):
    """Surviving target-bearing evidence cannot vanish from the boot scan."""

    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:witness-only-target",
        actor_id="did:sovereign:operator",
        reason="evidence must remain visible",
        operation_id="witness-only-target-hold",
    )
    await db.execute(
        "DELETE FROM hold_latches WHERE scope = ? AND target_id = ?",
        (held.receipt.scope.value, held.receipt.target_id),
    )
    await db.execute(
        "DELETE FROM hold_receipts WHERE receipt_id = ?",
        (held.receipt.receipt_id,),
    )
    await db.execute(
        "DELETE FROM hold_operation_witnesses WHERE operation_id = ?",
        (held.receipt.operation_id,),
    )

    with pytest.raises(HoldCorruptStateError, match="witness|receipt-count"):
        await store.read_boot_state()


@pytest.mark.asyncio
@pytest.mark.parametrize("witness_kind", ["content", "operation", "receipt-count"])
async def test_completed_witness_migration_never_reblesses_missing_evidence(
    hold_db, witness_kind
):
    """A later boot treats missing ledgers as corruption, not legacy state."""

    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:backfill",
        actor_id="did:sovereign:operator",
        reason="original evidence",
        operation_id="witness-must-survive",
    )
    if witness_kind == "content":
        # Deleting the digest after mutating the row was the dangerous case:
        # repeat startup used to hash the attacker-controlled replacement and
        # thereby bless it as the new integrity witness.
        await db.execute(
            "UPDATE hold_receipts SET reason = ? WHERE receipt_id = ?",
            ("tampered evidence", held.receipt.receipt_id),
        )
        await db.execute(
            "DELETE FROM hold_receipt_content_witnesses WHERE receipt_id = ?",
            (held.receipt.receipt_id,),
        )
    elif witness_kind == "operation":
        await db.execute(
            "DELETE FROM hold_operation_witnesses WHERE operation_id = ?",
            (held.receipt.operation_id,),
        )
    else:
        await db.execute(
            "DELETE FROM hold_receipt_witnesses "
            "WHERE scope = 'agent' AND target_id = ?",
            (held.receipt.target_id,),
        )

    with pytest.raises(
        HoldCorruptStateError,
        match="completed Hold witness migration",
    ):
        await store.ensure_schema()


@pytest.mark.asyncio
async def test_initialized_store_rejects_deleted_witness_migration_marker(hold_db):
    """An initialized v1 store may not reclassify current rows as legacy."""

    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:deleted-migration-marker",
        actor_id="did:sovereign:operator",
        reason="original evidence",
        operation_id="deleted-migration-marker-hold",
    )
    await db.execute(
        "UPDATE hold_receipts SET reason = ? WHERE receipt_id = ?",
        ("tampered evidence", held.receipt.receipt_id),
    )
    await db.execute(
        "DELETE FROM hold_receipt_content_witnesses WHERE receipt_id = ?",
        (held.receipt.receipt_id,),
    )
    await db.execute(
        "DELETE FROM hold_schema_migrations WHERE name = ?",
        ("hold_state_witness_ledgers_v1",),
    )

    with pytest.raises(
        HoldCorruptStateError,
        match="initialized Hold schema is missing.*migration",
    ):
        await store.ensure_schema()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["ensure", "boot", "effective", "set"])
async def test_external_history_anchor_rejects_wholesale_active_target_erasure(
    hold_db,
    operation,
):
    """Deleting one target and all its in-database witnesses cannot release it."""

    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:wholesale-erasure",
        actor_id="did:sovereign:operator",
        reason="must remain held",
        operation_id="wholesale-erasure-hold",
    )
    await db.execute(
        "DELETE FROM hold_operation_witnesses WHERE operation_id = ?",
        (held.receipt.operation_id,),
    )
    await db.execute(
        "DELETE FROM hold_receipt_content_witnesses WHERE receipt_id = ?",
        (held.receipt.receipt_id,),
    )
    await db.execute(
        "DELETE FROM hold_receipt_witnesses WHERE scope = ? AND target_id = ?",
        (held.receipt.scope.value, held.receipt.target_id),
    )
    await db.execute(
        "DELETE FROM hold_receipts WHERE receipt_id = ?",
        (held.receipt.receipt_id,),
    )
    await db.execute(
        "DELETE FROM hold_latches WHERE scope = ? AND target_id = ?",
        (held.receipt.scope.value, held.receipt.target_id),
    )

    with pytest.raises(HoldCorruptStateError, match="history anchor"):
        if operation == "ensure":
            await store.ensure_schema()
        elif operation == "boot":
            await store.read_boot_state()
        elif operation == "effective":
            await store.get_effective(held.receipt.target_id)
        else:
            await store.set_hold(
                authority=HoldAuthority.SOVEREIGN,
                scope="agent",
                target_id=held.receipt.target_id,
                actor_id="did:sovereign:operator",
                reason="must not recreate erased authority",
                operation_id="hold-after-wholesale-erasure",
            )


@pytest.mark.asyncio
async def test_stale_release_cannot_clear_a_replaced_hold(hold_db):
    _db, store = hold_db
    first = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:sovereign:one",
        reason="first reason",
        operation_id="hold-first",
    )
    second = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:sovereign:two",
        reason="replacement reason",
        operation_id="hold-second",
    )

    stale = await store.release_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:sovereign:one",
        reason="release old observation",
        operation_id="release-stale",
        expected_hold_receipt_id=first.receipt.receipt_id,
    )
    assert stale.receipt.disposition is HoldDisposition.REFUSED_STALE
    assert stale.current == second.current
    assert await store.get_hold("agent", "did:agent:kite") == second.current


@pytest.mark.asyncio
async def test_release_rejects_latch_with_missing_authority_receipt(hold_db):
    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:kite",
        actor_id="did:sovereign:operator",
        reason="investigate",
        operation_id="hold-before-receipt-loss",
    )
    await db.execute(
        "DELETE FROM hold_receipts WHERE receipt_id = ?",
        (held.receipt.receipt_id,),
    )

    with pytest.raises(HoldCorruptStateError, match="missing authority receipt"):
        await store.release_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:kite",
            actor_id="did:sovereign:operator",
            reason="must remain held",
            operation_id="release-without-authority",
            expected_hold_receipt_id=held.receipt.receipt_id,
        )

    row = await db.fetchone(
        "SELECT active, hold_receipt_id FROM hold_latches "
        "WHERE scope = ? AND target_id = ?",
        ("agent", "did:agent:kite"),
    )
    assert row == (1, held.receipt.receipt_id)
    assert (
        await db.fetchone(
            "SELECT receipt_id FROM hold_receipts WHERE operation_id = ?",
            ("release-without-authority",),
        )
        is None
    )


@pytest.mark.asyncio
async def test_release_rejects_latch_bound_to_another_targets_receipt(hold_db):
    db, store = hold_db
    first = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:first",
        actor_id="did:sovereign:operator",
        reason="first investigation",
        operation_id="hold-first-target",
    )
    other = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:other",
        actor_id="did:sovereign:operator",
        reason="other investigation",
        operation_id="hold-other-target",
    )
    await db.execute(
        "UPDATE hold_latches SET hold_receipt_id = ? "
        "WHERE scope = ? AND target_id = ?",
        (other.receipt.receipt_id, "agent", "did:agent:first"),
    )

    with pytest.raises(HoldCorruptStateError, match="does not match"):
        await store.release_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:first",
            actor_id="did:sovereign:operator",
            reason="must remain held",
            operation_id="release-mismatched-authority",
            expected_hold_receipt_id=other.receipt.receipt_id,
        )

    row = await db.fetchone(
        "SELECT active, hold_receipt_id FROM hold_latches "
        "WHERE scope = ? AND target_id = ?",
        ("agent", "did:agent:first"),
    )
    assert row == (1, other.receipt.receipt_id)
    assert first.receipt.receipt_id != other.receipt.receipt_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "target_id", "expected_lock"),
    [
        (HoldScope.AGENT, "did:agent:independent", False),
        (HoldScope.HOST, None, True),
    ],
)
async def test_mutation_locks_host_shape_only_for_host_scope(
    hold_db, monkeypatch, scope, target_id, expected_lock,
):
    _db, store = hold_db
    inspect_shape = AsyncMock(wraps=store._assert_host_latch_shape)
    monkeypatch.setattr(store, "_assert_host_latch_shape", inspect_shape)

    await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope=scope,
        target_id=target_id,
        actor_id="did:sovereign:operator",
        reason="scope-specific lock",
        operation_id=f"lock-{scope.value}",
    )

    inspect_shape.assert_awaited_once_with(for_update=expected_lock)


@pytest.mark.asyncio
async def test_receipt_and_latch_roll_back_as_one_unit(hold_db, monkeypatch):
    _db, store = hold_db
    insert = store._insert_receipt

    async def fail_after_receipt(**kwargs):
        await insert(**kwargs)
        raise RuntimeError("injected crash after receipt")

    monkeypatch.setattr(store, "_insert_receipt", fail_after_receipt)
    with pytest.raises(Exception, match="injected crash"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:kite",
            actor_id="did:sovereign:operator",
            reason="investigate",
            operation_id="rolled-back",
        )

    assert await store.get_hold("agent", "did:agent:kite") is None
    assert await store.get_receipt("rolled-back") is None


@pytest.mark.asyncio
async def test_failed_sqlite_mutation_does_not_publish_rolled_back_anchor(
    hold_db, monkeypatch
):
    """External evidence may not advance ahead of a failed DB transaction."""

    _db, store = hold_db
    stage = store._stage_history_candidate

    def fail_after_staging(payload):
        stage(payload)
        raise RuntimeError("injected failure after anchor staging")

    monkeypatch.setattr(store, "_stage_history_candidate", fail_after_staging)
    with pytest.raises(Exception, match="after anchor staging"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:rolled-back-anchor",
            actor_id="did:sovereign:operator",
            reason="must roll back together",
            operation_id="rolled-back-anchor",
        )

    monkeypatch.setattr(store, "_stage_history_candidate", stage)
    assert await store.get_hold("agent", "did:agent:rolled-back-anchor") is None
    assert await store.get_receipt("rolled-back-anchor") is None


@pytest.mark.asyncio
async def test_failed_sqlite_release_removes_known_rolled_back_candidate(
    hold_db, monkeypatch
):
    """A live release failure cleans its candidate before primary rollback."""

    _db, store = hold_db
    applied = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:failed-release",
        actor_id="did:sovereign:operator",
        reason="hold remains active",
        operation_id="hold-before-failed-release",
    )
    stage = store._stage_history_candidate

    def fail_after_staging(payload):
        stage(payload)
        raise RuntimeError("injected release failure after anchor staging")

    monkeypatch.setattr(store, "_stage_history_candidate", fail_after_staging)
    with pytest.raises(Exception, match="release failure after anchor staging"):
        await store.release_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:failed-release",
            actor_id="did:sovereign:operator",
            reason="must roll back release",
            operation_id="rolled-back-release",
            expected_hold_receipt_id=applied.receipt.receipt_id,
        )

    monkeypatch.setattr(store, "_stage_history_candidate", stage)
    restored = await store.get_hold("agent", "did:agent:failed-release")
    assert restored is not None
    assert restored.hold_receipt_id == applied.receipt.receipt_id
    assert await store.get_receipt("rolled-back-release") is None


@pytest.mark.asyncio
async def test_committed_sqlite_mutation_recovers_interrupted_anchor_promotion(
    hold_db, monkeypatch
):
    """A committed candidate can finish publication on the next live path."""

    _db, store = hold_db
    finish = store._finish_history_publication

    def interrupt_promotion(_payload):
        raise RuntimeError("injected interruption before anchor promotion")

    monkeypatch.setattr(store, "_finish_history_publication", interrupt_promotion)
    with pytest.raises(RuntimeError, match="before anchor promotion"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:committed-candidate",
            actor_id="did:sovereign:operator",
            reason="recover committed publication",
            operation_id="committed-candidate",
        )

    monkeypatch.setattr(store, "_finish_history_publication", finish)
    recovered = await store.get_hold("agent", "did:agent:committed-candidate")
    assert recovered is not None
    assert recovered.reason == "recover committed publication"
    assert await store.get_receipt("committed-candidate") is not None


@pytest.mark.asyncio
async def test_stale_candidate_cannot_replace_a_newer_stable_anchor(
    tmp_path,
    monkeypatch,
):
    """Restoring an old DB/candidate pair cannot erase a later active Hold."""

    path = tmp_path / "stale-candidate.db"
    old_database = tmp_path / "stale-candidate-old.db"
    old_candidate = tmp_path / "stale-candidate-old.pending"

    db = await AsyncDatabase.sqlite(str(path))
    store = HoldStore(db)
    await store.ensure_schema()

    def interrupt_promotion(_payload):
        raise RuntimeError("injected interruption before first promotion")

    monkeypatch.setattr(store, "_finish_history_publication", interrupt_promotion)
    with pytest.raises(RuntimeError, match="before first promotion"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:stale-candidate",
            actor_id="did:sovereign:operator",
            reason="first hold",
            operation_id="stale-candidate-first",
        )
    await db.close()
    shutil.copyfile(path, old_database)
    shutil.copyfile(store._history_candidate_path, old_candidate)

    db = await AsyncDatabase.sqlite(str(path))
    store = HoldStore(db)
    await store.ensure_schema()
    await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:stale-candidate",
        actor_id="did:sovereign:operator",
        reason="later active hold",
        operation_id="stale-candidate-later",
    )
    stable_path = store._history_anchor_path
    candidate_path = store._history_candidate_path
    assert stable_path is not None
    assert candidate_path is not None
    newer_anchor = stable_path.read_bytes()
    await db.close()

    shutil.copyfile(old_database, path)
    shutil.copyfile(old_candidate, candidate_path)
    restored = await AsyncDatabase.sqlite(str(path))
    try:
        with pytest.raises(
            HoldCorruptStateError,
            match="staged Hold history publication conflicts with the stable",
        ):
            await HoldStore(restored).ensure_schema()
        assert stable_path.read_bytes() == newer_anchor
    finally:
        await restored.close()


@pytest.mark.asyncio
async def test_sqlite_staged_evidence_rejects_ambiguous_primary_restore(
    tmp_path, monkeypatch
):
    """A staged candidate cannot be discarded after an ambiguous DB restore."""

    path = tmp_path / "ambiguous-publication.db"
    backup = tmp_path / "before-committed-hold.db"
    db = await AsyncDatabase.sqlite(str(path))
    store = HoldStore(db)
    await store.ensure_schema()
    await db.close()
    shutil.copyfile(path, backup)

    db = await AsyncDatabase.sqlite(str(path))
    store = HoldStore(db)
    await store.ensure_schema()

    def interrupt_promotion(_payload):
        raise RuntimeError("injected interruption after primary commit")

    monkeypatch.setattr(store, "_finish_history_publication", interrupt_promotion)
    with pytest.raises(RuntimeError, match="after primary commit"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:ambiguous-publication",
            actor_id="did:sovereign:operator",
            reason="must not disappear after restore",
            operation_id="ambiguous-publication",
        )
    await db.close()

    shutil.copyfile(backup, path)
    restored = await AsyncDatabase.sqlite(str(path))
    try:
        with pytest.raises(
            HoldCorruptStateError,
            match="ambiguous staged Hold history publication",
        ):
            await HoldStore(restored).ensure_schema()
    finally:
        await restored.close()


@pytest.mark.asyncio
async def test_postgres_external_candidate_recovers_committed_mutation(
    tmp_path,
    monkeypatch,
):
    """The external candidate bridges a crash after the primary PG commit."""

    primary = await AsyncDatabase.sqlite(str(tmp_path / "pg-primary-facade.db"))
    evidence = await AsyncDatabase.sqlite(str(tmp_path / "pg-evidence-facade.db"))
    store = HoldStore(primary)
    await store.ensure_schema()

    class _EvidenceFacade:
        backend_type = "postgres"

        async def fetchall(self, query, params=()):
            return await evidence.fetchall(query, params)

        async def execute(self, query, params=()):
            return await evidence.execute(query, params)

    @asynccontextmanager
    async def evidence_lock():
        yield

    # Keep the real SQLite primary so the mutation is a measured transaction,
    # but route its publication protocol through the same independent-DB code
    # used by PostgreSQL. This makes the crash boundary deterministic in unit
    # tests without requiring a second PostgreSQL service.
    store._history_anchor_path = None
    store._history_candidate_path = None
    store._bootstrap_intent_path = None
    store._evidence_lock_path = None
    store._evidence_db = _EvidenceFacade()
    monkeypatch.setattr(store, "_postgres_evidence_lock", evidence_lock)

    async def read_external_anchor():
        payload = await store._read_postgres_evidence(
            "hold_history_anchor_v1",
            label="history anchor",
        )
        if payload is None:
            return None
        return store._validate_history_anchor_payload(payload)

    monkeypatch.setattr(store, "_read_history_anchor", read_external_anchor)
    await store._write_postgres_evidence(
        "hold_history_anchor_v1",
        await store._current_history_anchor_payload(),
    )

    complete = store._complete_history_publication

    async def interrupt_promotion(_payload):
        raise RuntimeError("injected interruption after primary commit")

    monkeypatch.setattr(store, "_complete_history_publication", interrupt_promotion)
    with pytest.raises(RuntimeError, match="after primary commit"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:pg-publication",
            actor_id="did:sovereign:operator",
            reason="recover external candidate",
            operation_id="pg-external-candidate",
        )

    assert await store._read_external_history_candidate() is not None
    monkeypatch.setattr(store, "_complete_history_publication", complete)
    try:
        recovered = await store.get_hold("agent", "did:agent:pg-publication")
        assert recovered is not None
        assert recovered.reason == "recover external candidate"
        assert await store._read_external_history_candidate() is None
        assert await store._read_history_anchor() == (
            await store._current_history_anchor_payload()
        )
    finally:
        await primary.close()
        await evidence.close()


@pytest.mark.asyncio
async def test_postgres_rollback_candidate_cleanup_survives_repeated_cancellation(
    tmp_path,
    monkeypatch,
):
    """Caller cancellation cannot strand evidence for a rolled-back mutation."""

    primary = await AsyncDatabase.sqlite(str(tmp_path / "pg-cancel-primary.db"))
    evidence = await AsyncDatabase.sqlite(str(tmp_path / "pg-cancel-evidence.db"))
    store = HoldStore(primary)
    await store.ensure_schema()

    class _EvidenceFacade:
        backend_type = "postgres"

        async def fetchall(self, query, params=()):
            return await evidence.fetchall(query, params)

        async def execute(self, query, params=()):
            return await evidence.execute(query, params)

    @asynccontextmanager
    async def evidence_lock():
        yield

    store._history_anchor_path = None
    store._history_candidate_path = None
    store._bootstrap_intent_path = None
    store._evidence_lock_path = None
    store._evidence_db = _EvidenceFacade()
    monkeypatch.setattr(store, "_postgres_evidence_lock", evidence_lock)

    async def read_external_anchor():
        payload = await store._read_postgres_evidence(
            "hold_history_anchor_v1",
            label="history anchor",
        )
        if payload is None:
            return None
        return store._validate_history_anchor_payload(payload)

    monkeypatch.setattr(store, "_read_history_anchor", read_external_anchor)
    await store._write_postgres_evidence(
        "hold_history_anchor_v1",
        await store._current_history_anchor_payload(),
    )

    staged = asyncio.Event()
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    prepare = store._prepare_history_publication
    remove = store._remove_external_history_candidate

    async def pause_after_staging():
        payload = await prepare()
        staged.set()
        await asyncio.Future()
        return payload

    async def pause_before_cleanup():
        cleanup_started.set()
        await release_cleanup.wait()
        await remove()

    monkeypatch.setattr(store, "_prepare_history_publication", pause_after_staging)
    monkeypatch.setattr(
        store,
        "_remove_external_history_candidate",
        pause_before_cleanup,
    )
    mutation = asyncio.create_task(
        store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:cancelled-publication",
            actor_id="did:sovereign:operator",
            reason="rollback must retire its candidate",
            operation_id="cancelled-publication",
        )
    )
    try:
        await asyncio.wait_for(staged.wait(), timeout=1)
        mutation.cancel("first cancellation")
        await asyncio.wait_for(cleanup_started.wait(), timeout=1)
        mutation.cancel("repeated cancellation")
        await asyncio.sleep(0)
        assert not mutation.done()

        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await mutation
        assert cancelled.value.args == ("first cancellation",)

        monkeypatch.setattr(store, "_prepare_history_publication", prepare)
        monkeypatch.setattr(store, "_remove_external_history_candidate", remove)
        assert await store._read_external_history_candidate() is None
        assert await store.get_hold("agent", "did:agent:cancelled-publication") is None
        assert await store.get_receipt("cancelled-publication") is None
    finally:
        release_cleanup.set()
        if not mutation.done():
            mutation.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await mutation
        await primary.close()
        await evidence.close()


@pytest.mark.asyncio
async def test_sqlite_reader_waits_for_database_and_anchor_publication(
    tmp_path,
    monkeypatch,
):
    """A peer reader cannot observe either half of an evidence transition."""

    path = tmp_path / "serialized-publication.db"
    writer_db = await AsyncDatabase.sqlite(str(path))
    reader_db = await AsyncDatabase.sqlite(str(path))
    writer = HoldStore(writer_db)
    reader = HoldStore(reader_db)
    await writer.ensure_schema()
    candidate_staged = asyncio.Event()
    allow_commit = asyncio.Event()
    prepare = writer._prepare_history_publication

    async def pause_after_staging():
        payload = await prepare()
        candidate_staged.set()
        await allow_commit.wait()
        return payload

    monkeypatch.setattr(writer, "_prepare_history_publication", pause_after_staging)
    mutation = asyncio.create_task(
        writer.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:serialized-reader",
            actor_id="did:sovereign:operator",
            reason="publish as one protocol",
            operation_id="serialized-reader-hold",
        )
    )
    await candidate_staged.wait()
    read = asyncio.create_task(
        reader.get_hold("agent", "did:agent:serialized-reader")
    )
    await asyncio.sleep(0.05)
    reader_waited = not read.done()
    allow_commit.set()
    try:
        result, observed = await asyncio.gather(mutation, read)
        assert reader_waited
        assert observed == result.current
    finally:
        await writer_db.close()
        await reader_db.close()


@pytest.mark.asyncio
async def test_corrupt_active_latch_fails_closed(hold_db, monkeypatch):
    _db, store = hold_db
    monkeypatch.setattr(
        store,
        "_read_latch_row",
        AsyncMock(
            return_value=(
                "agent",
                "did:agent:kite",
                2,
                "receipt",
                "reason",
                "actor",
                "2026-08-28T00:00:00+00:00",
                1,
            )
        ),
    )
    with pytest.raises(HoldCorruptStateError, match="active flag"):
        await store.get_hold("agent", "did:agent:kite")


@pytest.mark.asyncio
async def test_greenfield_schema_rejects_foreign_host_target(hold_db):
    db, _store = hold_db
    with pytest.raises(Exception, match="CHECK constraint"):
        await db.execute(
            "INSERT INTO hold_latches (scope, target_id) VALUES (?, ?)",
            ("host", "foreign"),
        )
    with pytest.raises(Exception, match="CHECK constraint"):
        await db.execute(
            "INSERT INTO hold_receipts ("
            "receipt_id, operation_id, action, disposition, scope, target_id, "
            "reason, actor_id, occurred_at, expected_hold_receipt_id, "
            "prior_hold_receipt_id, resulting_hold_receipt_id"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "foreign-host-receipt",
                "foreign-host-operation",
                "hold",
                "applied",
                "host",
                "foreign",
                "invalid imported authority",
                "did:sovereign:operator",
                "2026-08-28T00:00:00+00:00",
                "",
                "",
                "foreign-host-receipt",
            ),
        )


@pytest.mark.asyncio
async def test_existing_foreign_host_receipt_fails_closed_on_every_state_path(
    hold_db,
):
    """Runtime validation remains load-bearing for upgraded/imported schemas."""

    db, store = hold_db
    await db.execute("PRAGMA ignore_check_constraints = ON")
    await db.execute(
        "INSERT INTO hold_receipts ("
        "receipt_id, operation_id, action, disposition, scope, target_id, "
        "reason, actor_id, occurred_at, expected_hold_receipt_id, "
        "prior_hold_receipt_id, resulting_hold_receipt_id"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "imported-foreign-host-receipt",
            "imported-foreign-host-operation",
            "hold",
            "applied",
            "host",
            "foreign",
            "invalid imported authority",
            "did:sovereign:operator",
            "2026-08-28T00:00:00+00:00",
            "",
            "",
            "imported-foreign-host-receipt",
        ),
    )
    await db.execute("PRAGMA ignore_check_constraints = OFF")

    with pytest.raises(HoldCorruptStateError, match="foreign target"):
        await store.get_hold("host")
    with pytest.raises(HoldCorruptStateError, match="foreign target"):
        await store.get_effective("did:agent:kite")
    with pytest.raises(HoldCorruptStateError, match="foreign target"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:kite",
            actor_id="did:sovereign:operator",
            reason="must fail closed",
            operation_id="foreign-host-receipt-mutation",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ["one", "effective"])
async def test_state_read_validates_projection_inside_one_locked_snapshot(
    hold_db,
    monkeypatch,
    read,
):
    db, store = hold_db
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:snapshot",
        actor_id="did:sovereign:operator",
        reason="snapshot authority",
        operation_id="snapshot-hold",
    )
    original_transaction = db.transaction
    original_validate = store._validate_latch_projection
    active = False
    transaction_modes: list[bool] = []
    locked_targets: list[tuple[tuple[HoldScope, str], ...]] = []

    @asynccontextmanager
    async def traced_transaction(*, immediate=False):
        nonlocal active
        transaction_modes.append(immediate)
        async with original_transaction(immediate=immediate):
            active = True
            try:
                yield
            finally:
                active = False

    async def inspect_projection(
        latch,
        scope,
        target_id,
        *,
        validate_global_history=True,
    ):
        assert active, "latch and receipt graph escaped their read snapshot"
        return await original_validate(
            latch,
            scope,
            target_id,
            validate_global_history=validate_global_history,
        )

    async def inspect_locks(targets):
        locked_targets.append(tuple(targets))

    monkeypatch.setattr(db, "transaction", traced_transaction)
    monkeypatch.setattr(store, "_validate_latch_projection", inspect_projection)
    monkeypatch.setattr(store, "_lock_read_targets", inspect_locks)

    if read == "one":
        assert await store.get_hold("agent", "did:agent:snapshot") == held.current
        assert locked_targets == [((HoldScope.AGENT, "did:agent:snapshot"),)]
    else:
        effective = await store.get_effective("did:agent:snapshot")
        assert effective.agent == held.current
        assert locked_targets == [
            (
                (HoldScope.HOST, "host"),
                (HoldScope.AGENT, "did:agent:snapshot"),
            )
        ]
    assert transaction_modes == [False]


@pytest.mark.asyncio
async def test_postgres_read_targets_take_shared_locks_in_global_order():
    execute = AsyncMock()
    store = HoldStore(
        SimpleNamespace(backend_type="postgres", execute=execute),
        evidence_db=SimpleNamespace(backend_type="postgres"),
    )

    await store._lock_read_targets(
        (
            (HoldScope.HOST, "host"),
            (HoldScope.AGENT, "did:agent:snapshot"),
            (HoldScope.HOST, "host"),
        )
    )

    assert [call.args for call in execute.await_args_list] == [
        (
            "SELECT pg_advisory_xact_lock_shared(hashtextextended(?, 0))",
            ("kestrel:hold:history-anchor",),
        ),
        (
            "SELECT pg_advisory_xact_lock_shared(hashtextextended(?, 0))",
            ("kestrel:hold:target:agent:did:agent:snapshot",),
        ),
        (
            "SELECT pg_advisory_xact_lock_shared(hashtextextended(?, 0))",
            ("kestrel:hold:target:host:host",),
        ),
    ]


@pytest.mark.asyncio
async def test_postgres_evidence_lock_rejects_same_database_identity():
    """Two pools do not become independent merely by being distinct objects."""

    @asynccontextmanager
    async def advisory_locks(_keys, **_kwargs):
        yield

    identity = (
        "kestrel-hold-rollback-domain-v1:"
        "00000000-0000-0000-0000-000000000001"
    )
    primary = _PostgresCustodyFacade(
        "cluster-primary",
        domain_identity=identity,
    )
    evidence = _PostgresCustodyFacade(
        "cluster-evidence",
        domain_identity=identity,
        backend=SimpleNamespace(advisory_locks=advisory_locks),
    )
    store = HoldStore(primary, evidence_db=evidence)

    with pytest.raises(HoldStateError, match="independent rollback domain"):
        async with store._postgres_evidence_lock():
            pass


@pytest.mark.asyncio
async def test_postgres_evidence_lock_uses_independent_service_session():
    """Both cluster sessions span the boundary in immutable cluster order."""

    events: list[object] = []

    def lock_backend(label):
        @asynccontextmanager
        async def advisory_locks(keys, **_kwargs):
            events.append(("lock", label, keys))
            try:
                yield
            finally:
                events.append(("unlock", label))

        return SimpleNamespace(advisory_locks=advisory_locks)

    primary = _PostgresCustodyFacade(
        "cluster-z-primary",
        domain_identity=(
            "kestrel-hold-rollback-domain-v1:"
            "00000000-0000-0000-0000-000000000001"
        ),
        backend=lock_backend("primary"),
    )
    evidence = _PostgresCustodyFacade(
        "cluster-a-evidence",
        domain_identity=(
            "kestrel-hold-rollback-domain-v1:"
            "00000000-0000-0000-0000-000000000002"
        ),
        backend=lock_backend("evidence"),
    )
    store = HoldStore(primary, evidence_db=evidence)

    async with store._postgres_evidence_lock():
        events.append("body")

    assert events == [
        ("lock", "evidence", ((0x004B4553, 0x484F4C44),)),
        ("lock", "primary", ((0x004B4553, 0x484F4C44),)),
        "body",
        ("unlock", "primary"),
        ("unlock", "evidence"),
    ]


@pytest.mark.asyncio
async def test_postgres_evidence_lock_pins_validated_operational_pair():
    """Role validation and the protected body cannot reselect either cluster."""

    class _PinnedFacade(_PostgresCustodyFacade):
        def __init__(self, cluster):
            super().__init__(cluster)
            self.session_depth = 0

        @asynccontextmanager
        async def operational_session(self, *, expected_cluster_identity=None):
            assert expected_cluster_identity == self.cluster
            self.session_depth += 1
            try:
                yield
            finally:
                self.session_depth -= 1

        async def fetchall(self, query, params=()):
            if "pg_control_system" not in query:
                assert self.session_depth == 1
            return await super().fetchall(query, params)

        async def execute(self, query, params=()):
            assert self.session_depth == 1
            return await super().execute(query, params)

    primary = _PinnedFacade("cluster-z-primary")
    evidence = _PinnedFacade("cluster-a-evidence")

    async with HoldStore(primary, evidence_db=evidence)._postgres_evidence_lock():
        assert primary.session_depth == 1
        assert evidence.session_depth == 1

    assert primary.session_depth == 0
    assert evidence.session_depth == 0


@pytest.mark.asyncio
async def test_postgres_evidence_lock_founds_distinct_domain_markers():
    """Fresh databases get durable identities before their first protocol lock."""

    @asynccontextmanager
    async def advisory_locks(_keys, **_kwargs):
        yield

    primary = _PostgresCustodyFacade("cluster-primary")
    evidence = _PostgresCustodyFacade(
        "cluster-evidence",
        backend=SimpleNamespace(advisory_locks=advisory_locks),
    )
    store = HoldStore(primary, evidence_db=evidence)

    async with store._postgres_evidence_lock():
        pass

    primary_domain = primary.metadata["hold_rollback_domain_id_v1"]
    evidence_domain = evidence.metadata["hold_rollback_domain_id_v1"]
    assert primary_domain != evidence_domain


@pytest.mark.asyncio
async def test_postgres_evidence_lock_rejects_two_databases_in_one_cluster():
    """Different database markers do not prove an independent restore domain."""

    @asynccontextmanager
    async def advisory_locks(_keys, **_kwargs):
        yield

    primary = _PostgresCustodyFacade("cluster-one")
    evidence = _PostgresCustodyFacade(
        "cluster-one",
        backend=SimpleNamespace(advisory_locks=advisory_locks),
    )

    with pytest.raises(HoldStateError, match="independent.*cluster"):
        async with HoldStore(primary, evidence_db=evidence)._postgres_evidence_lock():
            pass


@pytest.mark.asyncio
async def test_postgres_evidence_lock_rejects_swapped_custody_roles():
    """A configured evidence service can never become the protected primary."""

    @asynccontextmanager
    async def advisory_locks(_keys, **_kwargs):
        yield

    backend = SimpleNamespace(advisory_locks=advisory_locks)
    primary = _PostgresCustodyFacade("cluster-primary", backend=backend)
    evidence = _PostgresCustodyFacade("cluster-evidence", backend=backend)
    async with HoldStore(primary, evidence_db=evidence)._postgres_evidence_lock():
        pass

    with pytest.raises(HoldStateError, match="custody role|binding"):
        async with HoldStore(evidence, evidence_db=primary)._postgres_evidence_lock():
            pass


@pytest.mark.asyncio
async def test_reversed_concurrent_custody_boots_cannot_poison_role_metadata():
    """Opposite configurations serialize before either durable role write."""

    cluster_locks = {
        "cluster-a": asyncio.Lock(),
        "cluster-b": asyncio.Lock(),
    }

    class _LockBackend:
        def __init__(self, cluster):
            self.cluster = cluster

        @asynccontextmanager
        async def advisory_locks(self, keys, **_kwargs):
            assert keys == ((0x004B4553, 0x484F4C44),)
            async with cluster_locks[self.cluster]:
                yield

    database_a = _PostgresCustodyFacade(
        "cluster-a", backend=_LockBackend("cluster-a")
    )
    database_b = _PostgresCustodyFacade(
        "cluster-b", backend=_LockBackend("cluster-b")
    )
    arrivals = asyncio.Barrier(2)

    class _RacingStore(HoldStore):
        def __init__(self, db, *, evidence_db):
            super().__init__(db, evidence_db=evidence_db)
            self._first_cluster_read = True

        async def _assert_postgres_clusters_independent(self):
            identities = await super()._assert_postgres_clusters_independent()
            if self._first_cluster_read:
                self._first_cluster_read = False
                await arrivals.wait()
            return identities

    orientations = (
        _RacingStore(database_a, evidence_db=database_b),
        _RacingStore(database_b, evidence_db=database_a),
    )

    async def enter(store):
        async with store._postgres_evidence_lock():
            return None

    results = await asyncio.gather(
        *(enter(store) for store in orientations),
        return_exceptions=True,
    )

    assert sum(result is None for result in results) == 1
    assert sum(isinstance(result, HoldStateError) for result in results) == 1
    role_keys = {
        "hold_primary_custody_binding_v1",
        "hold_evidence_custody_binding_v1",
    }
    assert len(role_keys & database_a.metadata.keys()) == 1
    assert len(role_keys & database_b.metadata.keys()) == 1
    assert not role_keys <= database_a.metadata.keys()
    assert not role_keys <= database_b.metadata.keys()
    winner = orientations[results.index(None)]
    loser = orientations[1 - results.index(None)]
    async with winner._postgres_evidence_lock():
        pass
    with pytest.raises(HoldStateError, match="custody role|binding"):
        async with loser._postgres_evidence_lock():
            pass


def _custody_domain(number: int) -> str:
    return (
        "kestrel-hold-rollback-domain-v1:"
        f"00000000-0000-0000-0000-{number:012d}"
    )


def test_postgres_custody_preflight_accepts_fresh_independent_pair():
    validate_postgres_hold_custody(
        PostgresHoldCustodySnapshot("cluster-primary"),
        PostgresHoldCustodySnapshot("cluster-evidence"),
    )


def test_postgres_custody_preflight_rejects_wrong_durable_role():
    with pytest.raises(HoldStateError, match="wrong durable custody role"):
        validate_postgres_hold_custody(
            PostgresHoldCustodySnapshot(
                "cluster-primary",
                evidence_binding="old-evidence-role",
            ),
            PostgresHoldCustodySnapshot("cluster-evidence"),
        )


def test_postgres_custody_preflight_rejects_binding_without_domains():
    with pytest.raises(HoldStateError, match="lacks a durable rollback domain"):
        validate_postgres_hold_custody(
            PostgresHoldCustodySnapshot(
                "cluster-primary",
                primary_binding="persisted-binding",
            ),
            PostgresHoldCustodySnapshot("cluster-evidence"),
        )


def test_postgres_custody_preflight_accepts_valid_partial_publication():
    primary_domain = _custody_domain(1)
    evidence_domain = _custody_domain(2)
    binding = postgres_hold_custody_binding_payload(
        uuid4(),
        primary_domain,
        evidence_domain,
    )

    validate_postgres_hold_custody(
        PostgresHoldCustodySnapshot(
            "cluster-primary",
            domain_identity=primary_domain,
            primary_binding=binding,
        ),
        PostgresHoldCustodySnapshot(
            "cluster-evidence",
            domain_identity=evidence_domain,
        ),
    )


def test_postgres_custody_preflight_rejects_binding_for_another_pair():
    primary_domain = _custody_domain(1)
    evidence_domain = _custody_domain(2)
    binding = postgres_hold_custody_binding_payload(
        uuid4(),
        primary_domain,
        _custody_domain(3),
    )

    with pytest.raises(HoldStateError, match="does not match the configured pair"):
        validate_postgres_hold_custody(
            PostgresHoldCustodySnapshot(
                "cluster-primary",
                domain_identity=primary_domain,
                primary_binding=binding,
            ),
            PostgresHoldCustodySnapshot(
                "cluster-evidence",
                domain_identity=evidence_domain,
            ),
        )


def test_postgres_custody_preflight_rejects_disagreeing_bindings():
    primary_domain = _custody_domain(1)
    evidence_domain = _custody_domain(2)
    primary_binding = postgres_hold_custody_binding_payload(
        uuid4(), primary_domain, evidence_domain
    )
    evidence_binding = postgres_hold_custody_binding_payload(
        uuid4(), primary_domain, evidence_domain
    )

    with pytest.raises(HoldStateError, match="disagrees between databases"):
        validate_postgres_hold_custody(
            PostgresHoldCustodySnapshot(
                "cluster-primary",
                domain_identity=primary_domain,
                primary_binding=primary_binding,
            ),
            PostgresHoldCustodySnapshot(
                "cluster-evidence",
                domain_identity=evidence_domain,
                evidence_binding=evidence_binding,
            ),
        )


@pytest.mark.asyncio
async def test_postgres_custody_preflight_is_read_only_and_closes_raw_pools(
    monkeypatch,
):
    """The guard runs before schema init and owns both temporary pools."""

    from kestrel_sovereign.storage.db import postgres as postgres_module

    backends = []

    class _Backend:
        def __init__(self, *, dsn, min_pool_size, max_pool_size):
            self.dsn = dsn
            self.closed = False
            self.queries = []
            assert (min_pool_size, max_pool_size) == (1, 1)
            backends.append(self)

        async def connect(self):
            return None

        async def fetch_all(self, query, params=()):
            self.queries.append((query, params))
            assert query.lstrip().startswith("SELECT")
            if "pg_control_system" in query:
                return [(self.dsn,)]
            if "to_regclass" in query:
                return [(None,)]
            raise AssertionError(f"unexpected preflight query: {query}")

        @asynccontextmanager
        async def advisory_locks(self, keys, **_kwargs):
            assert keys == ((0x004B4553, 0x484F4C44),)
            yield

        async def close(self):
            self.closed = True

    monkeypatch.setattr(postgres_module, "PostgresBackend", _Backend)

    await preflight_postgres_hold_custody(
        "postgresql://primary/db",
        "postgresql://evidence/db",
    )

    assert len(backends) == 2
    assert all(backend.closed for backend in backends)
    assert all(len(backend.queries) == 3 for backend in backends)


@pytest.mark.asyncio
async def test_postgres_custody_preflight_waits_out_partial_role_publication(
    monkeypatch,
):
    """A two-database snapshot cannot straddle a publisher's role writes."""

    from kestrel_sovereign.storage.db import postgres as postgres_module

    primary_dsn = "postgresql://primary/db"
    evidence_dsn = "postgresql://evidence/db"
    clusters = {
        primary_dsn: "cluster-a",
        evidence_dsn: "cluster-b",
    }
    locks = {dsn: asyncio.Lock() for dsn in clusters}
    metadata = {dsn: {} for dsn in clusters}
    start_publisher = asyncio.Event()
    publisher_done = asyncio.Event()
    preflight_lock_depth = 0
    primary_domain = _custody_domain(1)
    evidence_domain = _custody_domain(2)
    binding = postgres_hold_custody_binding_payload(
        uuid4(), primary_domain, evidence_domain
    )

    class _Backend:
        def __init__(self, *, dsn, min_pool_size, max_pool_size):
            self.dsn = dsn
            assert (min_pool_size, max_pool_size) == (1, 1)

        async def connect(self):
            return None

        async def fetch_all(self, query, params=()):
            if "pg_control_system" in query:
                return [(clusters[self.dsn],)]
            if "to_regclass" in query:
                return [("agent_metadata",)]
            if "SELECT key, value" in query:
                if preflight_lock_depth:
                    return list(metadata[self.dsn].items())
                if self.dsn == primary_dsn:
                    # The old unlocked preflight captures this empty side,
                    # then its sibling query observes the completed publish.
                    rows = list(metadata[self.dsn].items())
                    start_publisher.set()
                    await publisher_done.wait()
                    return rows
                await publisher_done.wait()
                return list(metadata[self.dsn].items())
            raise AssertionError(f"unexpected custody query: {query}")

        @asynccontextmanager
        async def advisory_locks(self, keys, **_kwargs):
            nonlocal preflight_lock_depth
            assert keys == ((0x004B4553, 0x484F4C44),)
            async with locks[self.dsn]:
                preflight_lock_depth += 1
                start_publisher.set()
                try:
                    yield
                finally:
                    preflight_lock_depth -= 1

        async def close(self):
            return None

    async def publish_roles():
        await start_publisher.wait()
        async with locks[primary_dsn]:
            async with locks[evidence_dsn]:
                metadata[primary_dsn].update(
                    {
                        "hold_rollback_domain_id_v1": primary_domain,
                        "hold_primary_custody_binding_v1": binding,
                    }
                )
                metadata[evidence_dsn].update(
                    {
                        "hold_rollback_domain_id_v1": evidence_domain,
                        "hold_evidence_custody_binding_v1": binding,
                    }
                )
        publisher_done.set()

    monkeypatch.setattr(postgres_module, "PostgresBackend", _Backend)
    publisher = asyncio.create_task(publish_roles())
    await preflight_postgres_hold_custody(primary_dsn, evidence_dsn)
    await publisher

    assert metadata[evidence_dsn]["hold_rollback_domain_id_v1"] == evidence_domain


@pytest.mark.asyncio
async def test_postgres_hold_schema_initializes_preflight_validated_backends(
    monkeypatch,
    tmp_path,
):
    """Custody proof and schema writes retain one connected-pool identity."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.storage.db import postgres as postgres_module

    backends = []
    events: list[tuple[str, object]] = []

    class _Backend:
        def __init__(self, *, dsn, min_pool_size, max_pool_size):
            self.dsn = dsn
            self.validated = False
            assert (min_pool_size, max_pool_size) == (1, 1)
            backends.append(self)

        async def connect(self):
            events.append(("connect", self))

        async def fetch_all(self, query, params=()):
            events.append(("validate", self))
            if "pg_control_system" in query:
                return [(self.dsn,)]
            if "to_regclass" in query:
                self.validated = True
                return [(None,)]
            raise AssertionError(f"unexpected custody query: {query}")

        @asynccontextmanager
        async def advisory_locks(self, keys, **kwargs):
            label = {
                ((0x004B4553, 0x484F4C44),): "custody-lock",
                ((0x004B4553, 0x5343484D),): "schema-lock",
            }[keys]
            assert kwargs == {"expected_cluster_identity": self.dsn}
            events.append((label, self))
            yield

        async def close(self):
            events.append(("close", self))

    class _DB:
        def __init__(self, backend):
            self.backend = backend

        async def close(self):
            await self.backend.close()

    async def _from_connected(
        _cls,
        backend,
        *,
        initialization_guard=None,
        schema_initializer=None,
    ):
        assert backend.validated
        assert initialization_guard is not None
        assert schema_initializer is not None
        async with initialization_guard:
            events.append(("schema", backend))
        return _DB(backend)

    async def _reopen_by_dsn(*_args, **_kwargs):
        pytest.fail("validated Hold pools were discarded before schema init")

    monkeypatch.setattr(postgres_module, "PostgresBackend", _Backend)
    monkeypatch.setattr(
        AsyncDatabase,
        "from_connected_backend",
        classmethod(_from_connected),
    )
    monkeypatch.setattr(
        AsyncDatabase,
        "postgres",
        classmethod(_reopen_by_dsn),
    )

    primary, evidence, _pair_id = await initialize_postgres_hold_databases(
        "postgresql://primary/db",
        "postgresql://evidence/db",
        control_db_path=tmp_path / "host.db",
    )

    assert len(backends) == 2
    assert primary.backend is backends[0]
    assert evidence.backend is backends[1]
    for backend in backends:
        validation = max(
            index
            for index, event in enumerate(events)
            if event == ("validate", backend)
        )
        schema = events.index(("schema", backend))
        schema_lock = events.index(("schema-lock", backend))
        assert validation < schema_lock < schema


@pytest.mark.asyncio
async def test_postgres_pair_repoint_is_refused_before_schema_mutation(
    monkeypatch,
    tmp_path,
):
    """Two fresh replacement clusters cannot impersonate a first boot."""

    from kestrel_sovereign.hold import state as hold_state

    control = tmp_path / "host.db"
    established_pair = uuid4()
    hold_state.claim_hold_backend_custody(
        control,
        "postgres",
        postgres_pair_id=established_pair,
        postgres_primary_cluster_identity="established-primary",
        postgres_evidence_cluster_identity="established-evidence",
    )
    hold_state.commit_postgres_hold_pair_custody(control, established_pair)

    class _Backend:
        def __init__(self):
            self.close_count = 0

        async def close(self):
            self.close_count += 1

    primary_backend = _Backend()
    evidence_backend = _Backend()

    async def replacement_pair(*_args, **_kwargs):
        return (
            primary_backend,
            evidence_backend,
            "replacement-primary",
            "replacement-evidence",
            None,
        )

    async def forbidden_schema(*_args, **_kwargs):
        pytest.fail("replacement pair reached schema initialization")

    monkeypatch.setattr(
        hold_state,
        "_connect_postgres_hold_custody_backends",
        replacement_pair,
    )
    monkeypatch.setattr(
        AsyncDatabase,
        "from_connected_backend",
        classmethod(forbidden_schema),
    )

    with pytest.raises(HoldCorruptStateError, match="external pair identity"):
        await initialize_postgres_hold_databases(
            "postgresql://replacement/primary",
            "postgresql://replacement/evidence",
            control_db_path=control,
        )

    assert primary_backend.close_count == 1
    assert evidence_backend.close_count == 1


@pytest.mark.asyncio
async def test_external_pair_witness_refuses_fresh_databases_before_mutation(
    monkeypatch,
    tmp_path,
):
    """A disposable local filesystem cannot turn replacement DBs into boot one."""

    from kestrel_sovereign.hold import state as hold_state

    class _Backend:
        def __init__(self):
            self.close_count = 0

        async def close(self):
            self.close_count += 1

    primary_backend = _Backend()
    evidence_backend = _Backend()

    async def fresh_pair(*_args, **_kwargs):
        return (
            primary_backend,
            evidence_backend,
            "replacement-primary",
            "replacement-evidence",
            None,
        )

    async def forbidden_schema(*_args, **_kwargs):
        pytest.fail("replacement pair reached schema initialization")

    monkeypatch.setattr(
        hold_state,
        "_connect_postgres_hold_custody_backends",
        fresh_pair,
    )
    monkeypatch.setattr(
        AsyncDatabase,
        "from_connected_backend",
        classmethod(forbidden_schema),
    )
    control = tmp_path / "disposable" / "host.db"

    with pytest.raises(HoldCorruptStateError, match="replacement first boot"):
        await initialize_postgres_hold_databases(
            "postgresql://replacement/primary",
            "postgresql://replacement/evidence",
            control_db_path=control,
            expected_external_pair_id=uuid4(),
        )

    assert not hold_state.hold_backend_binding_path(control).exists()
    assert primary_backend.close_count == 1
    assert evidence_backend.close_count == 1


def test_external_pair_witness_must_match_established_databases():
    """The pinned witness cannot be silently rebound to another pair UUID."""

    from kestrel_sovereign.hold.state import (
        validate_external_postgres_hold_pair_id,
    )

    with pytest.raises(HoldCorruptStateError, match="verified migration"):
        validate_external_postgres_hold_pair_id(uuid4(), uuid4())


def test_committed_postgres_pair_refuses_missing_internal_identity(tmp_path):
    """A same-cluster rollback cannot erase both internal role bindings."""

    from kestrel_sovereign.hold import state as hold_state

    control = tmp_path / "host.db"
    pair_id = uuid4()
    hold_state.claim_hold_backend_custody(
        control,
        "postgres",
        postgres_pair_id=pair_id,
        postgres_primary_cluster_identity="primary-cluster",
        postgres_evidence_cluster_identity="evidence-cluster",
    )
    hold_state.commit_postgres_hold_pair_custody(control, pair_id)

    with pytest.raises(HoldCorruptStateError, match="lost a committed pair"):
        hold_state.validate_postgres_hold_pair_custody(
            control,
            internal_pair_id=None,
            primary_cluster_identity="primary-cluster",
            evidence_cluster_identity="evidence-cluster",
        )


@pytest.mark.asyncio
async def test_postgres_hold_pair_initializer_does_not_create_unrelated_core_schema(
    monkeypatch,
    tmp_path,
):
    """The Hold-only databases need no authority over unrelated core tables."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.storage.db import postgres as postgres_module

    backends = []

    class _Backend:
        backend_type = "postgres"

        def __init__(self, *, dsn, min_pool_size, max_pool_size):
            self.dsn = dsn
            self.statements = []
            self.closed = False
            assert (min_pool_size, max_pool_size) == (1, 1)
            backends.append(self)

        async def connect(self):
            return None

        async def fetch_all(self, query, params=()):
            if "pg_control_system" in query:
                return [(self.dsn,)]
            if "to_regclass" in query:
                return [(None,)]
            if query.startswith("EXPLAIN INSERT INTO agent_metadata"):
                return []
            raise AssertionError(f"unexpected custody query: {query}")

        async def execute(self, query, params=()):
            self.statements.append(query)

        @asynccontextmanager
        async def advisory_locks(self, keys, **_kwargs):
            assert keys in {
                ((0x004B4553, 0x484F4C44),),
                ((0x004B4553, 0x5343484D),),
            }
            yield

        async def close(self):
            self.closed = True

    async def _full_core_initializer(*_args, **_kwargs):
        pytest.fail("Hold startup invoked the unrelated full core initializer")

    monkeypatch.setattr(postgres_module, "PostgresBackend", _Backend)
    monkeypatch.setattr(AsyncDatabase, "_init_schema", _full_core_initializer)

    primary, evidence, _pair_id = await initialize_postgres_hold_databases(
        "postgresql://primary/db",
        "postgresql://evidence/db",
        control_db_path=tmp_path / "host.db",
    )
    try:
        assert len(backends) == 2
        assert all(backend.statements for backend in backends)
        assert all(
            "agent_metadata" in statement
            for backend in backends
            for statement in backend.statements
        )
    finally:
        await primary.close()
        await evidence.close()


@pytest.mark.asyncio
async def test_postgres_hold_pair_cold_starts_serialize_schema_per_database(
    monkeypatch,
    tmp_path,
):
    """Concurrent blank-pair starts cannot race PostgreSQL catalog creation."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.storage.db import postgres as postgres_module

    connect_barrier = asyncio.Barrier(4)
    schema_locks = {
        "postgresql://primary/db": asyncio.Lock(),
        "postgresql://evidence/db": asyncio.Lock(),
    }
    active = {dsn: 0 for dsn in schema_locks}
    max_active = {dsn: 0 for dsn in schema_locks}

    class _Backend:
        def __init__(self, *, dsn, min_pool_size, max_pool_size):
            self.dsn = dsn
            assert (min_pool_size, max_pool_size) == (1, 1)

        async def connect(self):
            await connect_barrier.wait()

        async def fetch_all(self, query, params=()):
            if "pg_control_system" in query:
                return [(self.dsn,)]
            if "to_regclass" in query:
                return [(None,)]
            raise AssertionError(f"unexpected custody query: {query}")

        @asynccontextmanager
        async def advisory_locks(self, keys, **_kwargs):
            assert keys in {
                ((0x004B4553, 0x484F4C44),),
                ((0x004B4553, 0x5343484D),),
            }
            async with schema_locks[self.dsn]:
                yield

        async def close(self):
            return None

    class _DB:
        def __init__(self, backend):
            self.backend = backend

        async def close(self):
            await self.backend.close()

    async def _from_connected(
        _cls,
        backend,
        *,
        initialization_guard=None,
        schema_initializer=None,
    ):
        assert initialization_guard is not None
        assert schema_initializer is not None
        async with initialization_guard:
            active[backend.dsn] += 1
            max_active[backend.dsn] = max(
                max_active[backend.dsn], active[backend.dsn]
            )
            try:
                # Reproduce the catalog window in which two CREATE TABLE IF NOT
                # EXISTS initializers would both pass the existence probe.
                await asyncio.sleep(0.01)
                if active[backend.dsn] != 1:
                    raise RuntimeError("duplicate catalog relation")
                return _DB(backend)
            finally:
                active[backend.dsn] -= 1

    monkeypatch.setattr(postgres_module, "PostgresBackend", _Backend)
    monkeypatch.setattr(
        AsyncDatabase,
        "from_connected_backend",
        classmethod(_from_connected),
    )

    pairs = await asyncio.gather(
        initialize_postgres_hold_databases(
            "postgresql://primary/db",
            "postgresql://evidence/db",
            control_db_path=tmp_path / "host.db",
        ),
        initialize_postgres_hold_databases(
            "postgresql://primary/db",
            "postgresql://evidence/db",
            control_db_path=tmp_path / "host.db",
        ),
    )

    assert len(pairs) == 2
    assert max_active == {
        "postgresql://primary/db": 1,
        "postgresql://evidence/db": 1,
    }


@pytest.mark.asyncio
async def test_postgres_hold_pair_initializer_closes_partial_schema_open(
    monkeypatch,
    tmp_path,
):
    """A failed second schema cannot strand either validated backend."""

    from kestrel_sovereign.storage.db import postgres as postgres_module

    backends = []

    class _Backend:
        backend_type = "postgres"

        def __init__(self, *, dsn, min_pool_size, max_pool_size):
            self.dsn = dsn
            self.close_count = 0
            assert (min_pool_size, max_pool_size) == (1, 1)
            backends.append(self)

        async def connect(self):
            return None

        async def fetch_all(self, query, params=()):
            if "pg_control_system" in query:
                return [(self.dsn,)]
            if "to_regclass" in query:
                return [(None,)]
            if query.startswith("EXPLAIN INSERT INTO agent_metadata"):
                if "evidence" in self.dsn:
                    raise RuntimeError("injected evidence schema failure")
                return []
            raise AssertionError(f"unexpected custody query: {query}")

        async def execute(self, _query, _params=()):
            return None

        @asynccontextmanager
        async def advisory_locks(self, keys, **_kwargs):
            assert keys in {
                ((0x004B4553, 0x484F4C44),),
                ((0x004B4553, 0x5343484D),),
            }
            yield

        async def close(self):
            self.close_count += 1

    monkeypatch.setattr(postgres_module, "PostgresBackend", _Backend)

    with pytest.raises(HoldCorruptStateError, match="agent/key conflict key"):
        await initialize_postgres_hold_databases(
            "postgresql://primary/db",
            "postgresql://evidence/db",
            control_db_path=tmp_path / "host.db",
        )

    assert len(backends) == 2
    assert [backend.close_count for backend in backends] == [1, 1]


@pytest.mark.asyncio
async def test_postgres_evidence_lock_recovers_partial_pair_binding(monkeypatch):
    """A crash between role writes resumes only the already-declared pair."""

    @asynccontextmanager
    async def advisory_locks(_keys, **_kwargs):
        yield

    backend = SimpleNamespace(advisory_locks=advisory_locks)
    primary = _PostgresCustodyFacade("cluster-primary", backend=backend)
    evidence = _PostgresCustodyFacade("cluster-evidence", backend=backend)
    interrupted = HoldStore(primary, evidence_db=evidence)
    write = interrupted._write_postgres_binding

    async def crash_before_evidence_binding(db, key, payload):
        if db is evidence:
            raise RuntimeError("injected crash before evidence role binding")
        await write(db, key, payload)

    monkeypatch.setattr(
        interrupted,
        "_write_postgres_binding",
        crash_before_evidence_binding,
    )
    with pytest.raises(RuntimeError, match="before evidence role binding"):
        async with interrupted._postgres_evidence_lock():
            pass

    assert "hold_primary_custody_binding_v1" in primary.metadata
    assert "hold_evidence_custody_binding_v1" not in evidence.metadata

    async with HoldStore(primary, evidence_db=evidence)._postgres_evidence_lock():
        pass
    assert (
        primary.metadata["hold_primary_custody_binding_v1"]
        == evidence.metadata["hold_evidence_custody_binding_v1"]
    )


@pytest.mark.asyncio
async def test_postgres_binding_race_does_not_strand_losing_evidence_domain():
    """A competing evidence pair loses before publishing its durable role."""

    primary = _PostgresCustodyFacade("cluster-primary")
    evidence_a = _PostgresCustodyFacade("cluster-evidence-a")
    evidence_b = _PostgresCustodyFacade("cluster-evidence-b")
    first_read = asyncio.Barrier(2)

    class _RacingStore(HoldStore):
        def __init__(self, db, *, evidence_db):
            super().__init__(db, evidence_db=evidence_db)
            self._first_role_read = True

        async def _read_postgres_custody_roles(self, evidence_db):
            roles = await super()._read_postgres_custody_roles(evidence_db)
            if self._first_role_read:
                self._first_role_read = False
                await first_read.wait()
            return roles

    results = await asyncio.gather(
        _RacingStore(
            primary, evidence_db=evidence_a
        )._assert_postgres_evidence_domain_independent(),
        _RacingStore(
            primary, evidence_db=evidence_b
        )._assert_postgres_evidence_domain_independent(),
        return_exceptions=True,
    )

    assert sum(result is None for result in results) == 1
    assert sum(isinstance(result, HoldStateError) for result in results) == 1
    primary_binding = primary.metadata["hold_primary_custody_binding_v1"]
    evidence_bindings = [
        evidence.metadata.get("hold_evidence_custody_binding_v1")
        for evidence in (evidence_a, evidence_b)
    ]
    assert evidence_bindings.count(primary_binding) == 1
    assert evidence_bindings.count(None) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phase", "fanout"),
    [("cluster", 2), ("domain", 2), ("bindings", 4)],
)
async def test_failed_parallel_custody_probe_awaits_cancelled_siblings(
    monkeypatch,
    phase,
    fanout,
):
    """Startup cleanup never races database probes left behind by a peer error."""

    primary = SimpleNamespace(backend_type="postgres")
    evidence = SimpleNamespace(backend_type="postgres")
    store = HoldStore(primary, evidence_db=evidence)
    all_started = asyncio.Event()
    never_finishes = asyncio.Event()
    started = 0
    cancelled: set[int] = set()

    async def probe(*_args, **_kwargs):
        nonlocal started
        probe_id = started
        started += 1
        if started == fanout:
            all_started.set()
        await all_started.wait()
        if probe_id == 0:
            raise RuntimeError("injected custody probe failure")
        try:
            await never_finishes.wait()
        finally:
            cancelled.add(probe_id)

    if phase == "cluster":
        monkeypatch.setattr(store, "_postgres_cluster_identity", probe)
        operation = store._assert_postgres_clusters_independent()
    elif phase == "domain":
        monkeypatch.setattr(store, "_postgres_domain_identity", probe)
        operation = store._assert_postgres_evidence_domain_independent()
    else:
        monkeypatch.setattr(store, "_read_postgres_binding", probe)
        operation = store._read_postgres_custody_roles(evidence)

    with pytest.raises(RuntimeError, match="injected custody probe failure"):
        await operation

    assert cancelled == set(range(1, fanout))


@pytest.mark.asyncio
async def test_postgres_public_read_uses_external_evidence_protocol(monkeypatch):
    """A live read cannot bypass recovery or the cross-service session lock."""

    events: list[str] = []
    store = HoldStore(
        SimpleNamespace(backend_type="postgres"),
        evidence_db=SimpleNamespace(backend_type="postgres"),
    )

    @asynccontextmanager
    async def evidence_lock():
        events.append("lock")
        try:
            yield
        finally:
            events.append("unlock")

    async def recover():
        events.append("recover")

    async def read(_scope, _target_id):
        events.append("read")
        return None

    monkeypatch.setattr(store, "_postgres_evidence_lock", evidence_lock)
    monkeypatch.setattr(store, "_recover_history_publication", recover)
    monkeypatch.setattr(store, "_get_hold", read)

    assert await store.get_hold("agent", "did:agent:protocol") is None
    assert events == ["lock", "recover", "read", "unlock"]


@pytest.mark.asyncio
async def test_postgres_missing_receipt_locks_history_before_validation(monkeypatch):
    """An absent operation is proved only inside the global history lock."""

    events: list[str] = []

    @asynccontextmanager
    async def transaction():
        yield

    store = HoldStore(
        SimpleNamespace(backend_type="postgres", transaction=transaction),
        evidence_db=SimpleNamespace(backend_type="postgres"),
    )

    async def lock_history():
        events.append("history-lock")

    async def validate(_operation_id):
        events.append("validate-operation")
        return None

    async def validate_global_history():
        events.append("validate-global-history")

    monkeypatch.setattr(store, "_lock_read_history", lock_history, raising=False)
    monkeypatch.setattr(store, "_validate_operation_witness", validate)
    monkeypatch.setattr(
        store,
        "_assert_global_history_intact",
        validate_global_history,
    )

    assert await store._get_receipt("missing-operation") is None
    assert events == [
        "history-lock",
        "validate-operation",
        "validate-global-history",
    ]


@pytest.mark.asyncio
async def test_postgres_writers_serialize_global_history_before_local_keys():
    """Cross-target writers cannot publish lost-update history heads."""

    execute = AsyncMock()
    store = HoldStore(
        SimpleNamespace(backend_type="postgres", execute=execute),
        evidence_db=SimpleNamespace(backend_type="postgres"),
    )

    await store._lock_operation_and_target(
        "operation-one",
        HoldScope.AGENT,
        "did:agent:snapshot",
    )

    assert [call.args for call in execute.await_args_list] == [
        (
            "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))",
            ("kestrel:hold:history-anchor",),
        ),
        (
            "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))",
            ("kestrel:hold:operation:operation-one",),
        ),
        (
            "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))",
            ("kestrel:hold:target:agent:did:agent:snapshot",),
        ),
    ]


def test_authority_graph_walk_is_linear_in_number_of_receipts():
    class CountingConsumers(dict[str, HoldReceipt]):
        get_count = 0

        def get(self, key, default=None):
            self.get_count += 1
            return super().get(key, default)

    authorities: dict[str, HoldReceipt] = {}
    consumers = CountingConsumers()
    previous = ""
    count = 2_000
    for index in range(count):
        receipt_id = f"hold-{index}"
        receipt = HoldReceipt(
            receipt_id=receipt_id,
            operation_id=f"operation-{index}",
            action=HoldAction.HOLD,
            disposition=HoldDisposition.APPLIED,
            scope=HoldScope.AGENT,
            target_id="did:agent:linear",
            reason="linear history",
            actor_id="did:sovereign:operator",
            occurred_at=f"2026-08-28T00:00:{index:05d}+00:00",
            expected_hold_receipt_id="",
            prior_hold_receipt_id=previous,
            resulting_hold_receipt_id=receipt_id,
            authority=HoldAuthority.SOVEREIGN,
        )
        authorities[receipt_id] = receipt
        if previous:
            consumers[previous] = receipt
        previous = receipt_id

    assert _terminal_authority_ids(authorities, consumers) == {previous}
    assert consumers.get_count <= count


@pytest.mark.asyncio
async def test_upgraded_foreign_host_row_fails_closed_for_reads_and_mutation(
    tmp_path,
):
    """Existing v1 tables lack the new CHECK, so runtime validation is load-bearing."""

    db = await AsyncDatabase.sqlite(str(tmp_path / "legacy-hold.db"))
    await db.execute(
        "CREATE TABLE hold_latches ("
        "scope TEXT NOT NULL, target_id TEXT NOT NULL, "
        "active INTEGER NOT NULL DEFAULT 0, "
        "hold_receipt_id TEXT NOT NULL DEFAULT '', "
        "reason TEXT NOT NULL DEFAULT '', actor_id TEXT NOT NULL DEFAULT '', "
        "set_at TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0, "
        "PRIMARY KEY (scope, target_id), "
        "CHECK (scope IN ('host', 'agent')), CHECK (active IN (0, 1)), "
        "CHECK (revision >= 0))"
    )
    await db.execute(
        "INSERT INTO hold_latches "
        "(scope, target_id, active, hold_receipt_id, reason, actor_id, set_at) "
        "VALUES ('host', 'foreign', 1, 'receipt', 'reason', 'actor', 'time')"
    )
    store = HoldStore(db)
    await store.ensure_schema()
    try:
        with pytest.raises(HoldCorruptStateError, match="foreign target"):
            await store.get_hold("host")
        with pytest.raises(HoldCorruptStateError, match="foreign target"):
            await store.get_effective("did:agent:kite")
        with pytest.raises(HoldCorruptStateError, match="foreign target"):
            await store.set_hold(
                authority=HoldAuthority.SOVEREIGN,
                scope="agent",
                target_id="did:agent:kite",
                actor_id="did:sovereign:operator",
                reason="must fail closed",
                operation_id="foreign-host-row",
            )
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_external_initialization_witness_rejects_total_hold_schema_loss(
    tmp_path,
):
    """The tables cannot erase the only evidence that Hold was initialized."""

    path = tmp_path / "replaceable-hold.db"
    first_db = await AsyncDatabase.sqlite(str(path))
    first = HoldStore(first_db)
    await first.ensure_schema()
    await first.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:held-before-loss",
        actor_id="did:sovereign:operator",
        reason="must survive replacement",
        operation_id="hold-before-total-schema-loss",
    )
    await first_db.close()

    second_db = await AsyncDatabase.sqlite(str(path))
    try:
        for table in (
            "hold_operation_witnesses",
            "hold_receipt_content_witnesses",
            "hold_receipt_witnesses",
            "hold_receipts",
            "hold_latches",
            "hold_schema_migrations",
        ):
            await second_db.execute(f"DROP TABLE {table}")

        with pytest.raises(HoldCorruptStateError, match="schema.*missing"):
            await HoldStore(second_db).ensure_schema()
    finally:
        await second_db.close()


@pytest.mark.asyncio
async def test_external_history_anchor_rejects_empty_initialized_backup_restore(
    tmp_path,
):
    """Rolling back only the database cannot erase a later durable Hold."""

    path = tmp_path / "rollback-hold.db"
    backup = tmp_path / "empty-initialized-hold.db"
    first_db = await AsyncDatabase.sqlite(str(path))
    first = HoldStore(first_db)
    await first.ensure_schema()
    await first_db.close()
    shutil.copyfile(path, backup)

    held_db = await AsyncDatabase.sqlite(str(path))
    held_store = HoldStore(held_db)
    await held_store.ensure_schema()
    await held_store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:rolled-back",
        actor_id="did:sovereign:operator",
        reason="must survive rollback",
        operation_id="hold-before-empty-restore",
    )
    await held_db.close()

    shutil.copyfile(backup, path)
    restored_db = await AsyncDatabase.sqlite(str(path))
    try:
        with pytest.raises(HoldCorruptStateError, match="history anchor"):
            await HoldStore(restored_db).ensure_schema()
    finally:
        await restored_db.close()


@pytest.mark.asyncio
async def test_custody_head_rejects_synchronized_sqlite_family_rollback(
    tmp_path,
):
    """A stopped restore cannot roll the DB and basename sidecars back together."""

    path = tmp_path / "synchronized-rollback.db"
    backup = tmp_path / "old-family"
    backup.mkdir()
    first_db = await AsyncDatabase.sqlite(str(path))
    first = HoldStore(first_db)
    await first.ensure_schema()
    await first_db.close()
    for artifact in tmp_path.glob(f"{path.name}*"):
        shutil.copyfile(artifact, backup / artifact.name)

    held_db = await AsyncDatabase.sqlite(str(path))
    held = HoldStore(held_db)
    await held.ensure_schema()
    mutation = await held.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="host",
        actor_id="did:sovereign:operator",
        reason="must survive a synchronized family restore",
        operation_id="hold-before-synchronized-family-restore",
    )
    assert mutation.current is not None
    await held_db.close()

    for artifact in backup.iterdir():
        shutil.copyfile(artifact, tmp_path / artifact.name)

    restored_db = await AsyncDatabase.sqlite(str(path))
    try:
        with pytest.raises(HoldCorruptStateError, match="custody marker"):
            await HoldStore(restored_db).ensure_schema()
    finally:
        await restored_db.close()


@pytest.mark.asyncio
async def test_sqlite_recovers_anchor_published_before_custody_head(
    tmp_path,
    monkeypatch,
):
    """A crash between the two external heads remains provably recoverable."""

    path = tmp_path / "interrupted-custody-head.db"
    db = await AsyncDatabase.sqlite(str(path))
    store = HoldStore(db)
    await store.ensure_schema()
    publish_custody = store._write_sqlite_custody_marker

    def interrupt_custody_publication(_history_anchor):
        raise RuntimeError("injected interruption before custody head")

    monkeypatch.setattr(
        store,
        "_write_sqlite_custody_marker",
        interrupt_custody_publication,
    )
    with pytest.raises(RuntimeError, match="before custody head"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="host",
            actor_id="did:sovereign:operator",
            reason="committed before external publication completed",
            operation_id="interrupted-custody-head-hold",
        )
    monkeypatch.setattr(store, "_write_sqlite_custody_marker", publish_custody)
    await db.close()
    path.chmod(0o600)

    diagnostic_state = validate_sqlite_hold_readiness(path)
    assert len(diagnostic_state) == 1
    assert diagnostic_state[0].scope is HoldScope.HOST

    reopened_db = await AsyncDatabase.sqlite(str(path))
    reopened = HoldStore(reopened_db)
    try:
        await reopened.ensure_schema()
        boot_state = await reopened.read_boot_state()
        assert len(boot_state) == 1
        assert boot_state[0].scope is HoldScope.HOST
        assert reopened._history_candidate_path is not None
        assert not reopened._history_candidate_path.exists()
    finally:
        await reopened_db.close()


@pytest.mark.asyncio
async def test_postgres_external_anchor_rejects_primary_snapshot_rollback(
    tmp_path,
):
    """A primary restore cannot restore the independent evidence head with it."""

    primary_path = tmp_path / "postgres-primary-facade.db"
    backup_path = tmp_path / "postgres-primary-empty-backup.db"
    evidence = await AsyncDatabase.sqlite(
        str(tmp_path / "postgres-independent-evidence-facade.db")
    )

    class _PostgresFacade:
        backend_type = "postgres"

        def __init__(self, inner):
            self._inner = inner

        async def fetchall(self, query, params=()):
            return await self._inner.fetchall(query, params)

        async def execute(self, query, params=()):
            return await self._inner.execute(query, params)

    evidence_facade = _PostgresFacade(evidence)
    primary = await AsyncDatabase.sqlite(str(primary_path))
    await _create_legacy_hold_tables(primary)
    await _create_hold_schema_migrations(primary)
    empty = HoldStore(_PostgresFacade(primary), evidence_db=evidence_facade)
    await empty._write_history_anchor()
    await empty._write_initialization_witness()
    await primary.close()
    shutil.copyfile(primary_path, backup_path)

    held_primary = await AsyncDatabase.sqlite(str(primary_path))
    held = HoldStore(
        _PostgresFacade(held_primary),
        evidence_db=evidence_facade,
    )
    await held_primary.execute(
        "INSERT INTO hold_receipts ("
        "receipt_id, operation_id, action, disposition, scope, target_id, "
        "reason, actor_id, occurred_at, expected_hold_receipt_id, "
        "prior_hold_receipt_id, resulting_hold_receipt_id"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "postgres-rollback-receipt",
            "postgres-rollback-operation",
            "hold",
            "applied",
            "agent",
            "did:agent:postgres-rollback",
            "must remain held",
            "did:sovereign:operator",
            "2026-08-31T00:00:00+00:00",
            "",
            "",
            "postgres-rollback-receipt",
        ),
    )
    await held._write_history_anchor()
    await held_primary.close()

    shutil.copyfile(backup_path, primary_path)
    restored_primary = await AsyncDatabase.sqlite(str(primary_path))
    restored = HoldStore(
        _PostgresFacade(restored_primary),
        evidence_db=evidence_facade,
    )
    try:
        with pytest.raises(HoldCorruptStateError, match="history anchor"):
            await restored._assert_history_anchor_intact()
    finally:
        await restored_primary.close()
        await evidence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["missing", "malformed"])
async def test_initialized_store_rejects_missing_or_malformed_history_anchor(
    tmp_path,
    damage,
):
    path = tmp_path / f"damaged-anchor-{damage}.db"
    db = await AsyncDatabase.sqlite(str(path))
    try:
        store = HoldStore(db)
        await store.ensure_schema()
        anchor_path = store._history_anchor_path
        assert anchor_path is not None
        if damage == "missing":
            anchor_path.unlink()
        else:
            anchor_path.write_bytes(b"not a valid history anchor\n")

        with pytest.raises(HoldCorruptStateError, match="history anchor"):
            await store.ensure_schema()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_initialization_witness_is_not_visible_until_payload_is_complete(
    tmp_path,
    monkeypatch,
):
    """Concurrent boot can observe only absence or a complete witness."""

    from kestrel_sovereign.hold import state as hold_state_module

    database_path = tmp_path / "atomic-witness.db"
    witness_path = hold_initialization_witness_path(database_path)
    db = await AsyncDatabase.sqlite(str(database_path))
    observed_final_path: list[bool] = []
    real_write = os.write

    def observe_before_write(descriptor, payload):
        if bytes(payload) == hold_state_module._INITIALIZATION_WITNESS_PAYLOAD:
            observed_final_path.append(witness_path.exists())
        return real_write(descriptor, payload)

    monkeypatch.setattr(hold_state_module.os, "write", observe_before_write)
    try:
        await HoldStore(db).ensure_schema()
    finally:
        await db.close()

    assert observed_final_path
    assert not any(observed_final_path)


@pytest.mark.asyncio
async def test_sqlite_evidence_protocol_uses_windows_byte_range_lock(
    tmp_path,
    monkeypatch,
):
    """Durable Hold remains available on the advertised Windows platform."""

    from kestrel_sovereign.hold import state as hold_state_module

    events: list[tuple[int, int]] = []

    class _FakeMsvcrt:
        LK_NBLCK = 1
        LK_UNLCK = 2

        @staticmethod
        def locking(descriptor, mode, length):
            assert os.lseek(descriptor, 0, os.SEEK_CUR) == 0
            assert os.fstat(descriptor).st_size >= 1
            events.append((mode, length))

    monkeypatch.setattr(hold_state_module, "fcntl", None)
    monkeypatch.setattr(hold_state_module, "msvcrt", _FakeMsvcrt, raising=False)
    path = tmp_path / "windows-lock.db"
    db = await AsyncDatabase.sqlite(str(path))
    try:
        await HoldStore(db).ensure_schema()
    finally:
        await db.close()

    assert events == [(_FakeMsvcrt.LK_NBLCK, 1), (_FakeMsvcrt.LK_UNLCK, 1)]


@pytest.mark.asyncio
async def test_concurrent_sqlite_initializers_share_one_evidence_protocol(
    tmp_path,
    monkeypatch,
):
    """A peer boot waits while the first boot publishes durable evidence."""

    path = tmp_path / "concurrent-initialization.db"
    first_db = await AsyncDatabase.sqlite(str(path))
    second_db = await AsyncDatabase.sqlite(str(path))
    first = HoldStore(first_db)
    second = HoldStore(second_db)
    publication_entered = asyncio.Event()
    allow_publication = asyncio.Event()
    publish = first._write_history_anchor

    async def paused_publication():
        publication_entered.set()
        await allow_publication.wait()
        await publish()

    monkeypatch.setattr(first, "_write_history_anchor", paused_publication)
    first_boot = asyncio.create_task(first.ensure_schema())
    await publication_entered.wait()
    second_boot = asyncio.create_task(second.ensure_schema())
    await asyncio.sleep(0.05)
    second_waited = not second_boot.done()
    allow_publication.set()
    results = await asyncio.gather(first_boot, second_boot, return_exceptions=True)
    try:
        assert second_waited
        assert results == [None, None]
    finally:
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_sqlite_bootstrap_intent_recovers_after_schema_commit(
    tmp_path,
    monkeypatch,
):
    """Committed schema without final evidence resumes only from prior intent."""

    path = tmp_path / "interrupted-bootstrap.db"
    db = await AsyncDatabase.sqlite(str(path))
    store = HoldStore(db)
    publish = store._write_history_anchor

    async def interrupt_publication():
        raise RuntimeError("injected interruption after schema commit")

    monkeypatch.setattr(store, "_write_history_anchor", interrupt_publication)
    with pytest.raises(RuntimeError, match="after schema commit"):
        await store.ensure_schema()

    monkeypatch.setattr(store, "_write_history_anchor", publish)
    try:
        await store.ensure_schema()
        assert await store.get_hold("host") is None
        assert store._bootstrap_intent_path is not None
        assert not store._bootstrap_intent_path.exists()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_bootstrap_intent_cannot_reanchor_different_receipt_history(tmp_path):
    """A restored bootstrap marker authorizes only its recorded receipt head."""

    path = tmp_path / "bootstrap-history-binding.db"
    db = await AsyncDatabase.sqlite(str(path))
    store = HoldStore(db)
    await store.ensure_schema()
    await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="host",
        actor_id="did:sovereign:operator",
        reason="survives evidence restore",
        operation_id="bootstrap-binding-hold",
    )
    assert store._initialization_witness_path is not None
    assert store._history_anchor_path is not None
    store._initialization_witness_path.unlink()
    store._history_anchor_path.unlink()
    store._write_bootstrap_intent(
        store._history_anchor_payload_from_rows(
            [], anchor_format=_HistoryAnchorFormat.V2
        )
    )

    try:
        with pytest.raises(
            HoldCorruptStateError,
            match="bootstrap intent does not match receipt history",
        ):
            await store.ensure_schema()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_stale_bootstrap_intent_cannot_replace_a_newer_stable_anchor(
    tmp_path,
):
    """Bootstrap recovery refuses an older DB/intent pair after a later Hold."""

    path = tmp_path / "stale-bootstrap.db"
    old_database = tmp_path / "stale-bootstrap-old.db"

    db = await AsyncDatabase.sqlite(str(path))
    store = HoldStore(db)
    await store.ensure_schema()
    await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:stale-bootstrap",
        actor_id="did:sovereign:operator",
        reason="first hold",
        operation_id="stale-bootstrap-first",
    )
    old_anchor = await store._current_history_anchor_payload()
    await db.close()
    shutil.copyfile(path, old_database)

    db = await AsyncDatabase.sqlite(str(path))
    store = HoldStore(db)
    await store.ensure_schema()
    await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id="did:agent:stale-bootstrap",
        actor_id="did:sovereign:operator",
        reason="later active hold",
        operation_id="stale-bootstrap-later",
    )
    witness_path = store._initialization_witness_path
    stable_path = store._history_anchor_path
    assert witness_path is not None
    assert stable_path is not None
    newer_anchor = stable_path.read_bytes()
    await db.close()

    shutil.copyfile(old_database, path)
    store._remove_file_evidence(witness_path, label="test initialization witness")
    store._write_bootstrap_intent(old_anchor)
    restored = await AsyncDatabase.sqlite(str(path))
    try:
        with pytest.raises(
            HoldCorruptStateError,
            match="bootstrap intent conflicts with the stable history anchor",
        ):
            await HoldStore(restored).ensure_schema()
        assert stable_path.read_bytes() == newer_anchor
    finally:
        await restored.close()


@pytest.mark.asyncio
async def test_ensure_schema_does_not_self_chain_typed_failure(
    hold_db,
    monkeypatch,
):
    """A direct Hold refusal remains inspectable as a normal exception chain."""

    _db, store = hold_db
    refusal = HoldCorruptStateError("injected typed refusal")
    monkeypatch.setattr(
        store,
        "_ensure_external_schema_protocol",
        AsyncMock(side_effect=refusal),
    )

    with pytest.raises(HoldCorruptStateError) as caught:
        await store.ensure_schema()

    assert caught.value is refusal
    assert caught.value.__cause__ is not caught.value


@pytest.mark.asyncio
async def test_imported_duplicate_latch_fails_closed_before_schema_ready(tmp_path):
    """A legacy table cannot publish readiness with ambiguous projections."""

    db = await AsyncDatabase.sqlite(str(tmp_path / "duplicate-latch.db"))
    await db.execute(
        "CREATE TABLE hold_latches ("
        "scope TEXT NOT NULL, target_id TEXT NOT NULL, "
        "active INTEGER NOT NULL DEFAULT 0, "
        "hold_receipt_id TEXT NOT NULL DEFAULT '', "
        "reason TEXT NOT NULL DEFAULT '', actor_id TEXT NOT NULL DEFAULT '', "
        "set_at TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0)"
    )
    await db.execute(
        "INSERT INTO hold_latches (scope, target_id) VALUES (?, ?)",
        ("agent", "did:agent:duplicate"),
    )
    await db.execute(
        "INSERT INTO hold_latches (scope, target_id) VALUES (?, ?)",
        ("agent", "did:agent:duplicate"),
    )
    store = HoldStore(db)
    try:
        with pytest.raises(
            HoldCorruptStateError,
            match="cannot enforce its required unique key",
        ):
            await store.ensure_schema()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_legacy_latch_without_unique_key_is_repaired_before_ready(tmp_path):
    """Boot must not publish a store whose first upsert cannot execute."""

    db = await AsyncDatabase.sqlite(str(tmp_path / "keyless-latch.db"))
    await db.execute(
        "CREATE TABLE hold_latches ("
        "scope TEXT NOT NULL, target_id TEXT NOT NULL, "
        "active INTEGER NOT NULL DEFAULT 0, "
        "hold_receipt_id TEXT NOT NULL DEFAULT '', "
        "reason TEXT NOT NULL DEFAULT '', actor_id TEXT NOT NULL DEFAULT '', "
        "set_at TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0)"
    )
    store = HoldStore(db)
    try:
        await store.ensure_schema()
        mutation = await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:keyless-legacy",
            actor_id="did:sovereign:operator",
            reason="prove the migrated upsert",
            operation_id="keyless-legacy-upsert",
        )
        assert mutation.current is not None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_legacy_latch_rejects_wrong_index_occupying_migration_name(tmp_path):
    """Index-name presence cannot stand in for the conflict key itself."""

    db = await AsyncDatabase.sqlite(str(tmp_path / "wrong-latch-index.db"))
    await db.execute(
        "CREATE TABLE hold_latches ("
        "scope TEXT NOT NULL, target_id TEXT NOT NULL, "
        "active INTEGER NOT NULL DEFAULT 0, "
        "hold_receipt_id TEXT NOT NULL DEFAULT '', "
        "reason TEXT NOT NULL DEFAULT '', actor_id TEXT NOT NULL DEFAULT '', "
        "set_at TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0)"
    )
    await db.execute(
        "CREATE UNIQUE INDEX idx_hold_latches_scope_target_unique "
        "ON hold_latches(target_id)"
    )
    try:
        with pytest.raises(
            HoldCorruptStateError,
            match="cannot resolve its required scope/target conflict key",
        ):
            await HoldStore(db).ensure_schema()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_legacy_latch_rejects_repeated_column_conflict_index(tmp_path):
    """Column-set equality cannot hide an unusable extra index position."""

    path = tmp_path / "repeated-latch-index.db"
    db = await AsyncDatabase.sqlite(str(path))
    await db.execute(
        "CREATE TABLE hold_latches ("
        "scope TEXT NOT NULL, target_id TEXT NOT NULL, "
        "active INTEGER NOT NULL DEFAULT 0, "
        "hold_receipt_id TEXT NOT NULL DEFAULT '', "
        "reason TEXT NOT NULL DEFAULT '', actor_id TEXT NOT NULL DEFAULT '', "
        "set_at TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0)"
    )
    await db.execute(
        "CREATE UNIQUE INDEX idx_hold_latches_scope_target_unique "
        "ON hold_latches(scope, target_id, target_id)"
    )
    try:
        with closing(sqlite3.connect(path)) as connection, connection:
            snapshot = _sqlite_hold_snapshot(connection)
        _assert_original_sqlite_closed(connection)
        assert (
            "hold_latches",
            frozenset(("scope", "target_id")),
        ) not in (snapshot.resolvable_conflict_keys or frozenset())
        with pytest.raises(
            HoldCorruptStateError,
            match="cannot resolve its required scope/target conflict key",
        ):
            await HoldStore(db).ensure_schema()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_legacy_receipt_witness_rejects_wrong_named_conflict_index(tmp_path):
    """Every upsert arbiter is proven before the Hold store becomes ready."""

    db = await AsyncDatabase.sqlite(str(tmp_path / "wrong-witness-index.db"))
    store = HoldStore(db)
    await store.ensure_schema()
    await store.read_boot_state()
    await db.execute(
        "DROP INDEX idx_hold_receipt_witnesses_scope_target_unique"
    )
    await db.execute(
        "ALTER TABLE hold_receipt_witnesses "
        "RENAME TO hold_receipt_witnesses_valid"
    )
    await db.execute(
        "CREATE TABLE hold_receipt_witnesses ("
        "scope TEXT NOT NULL, target_id TEXT NOT NULL, "
        "receipt_count INTEGER NOT NULL)"
    )
    await db.execute(
        "INSERT INTO hold_receipt_witnesses "
        "SELECT * FROM hold_receipt_witnesses_valid"
    )
    await db.execute("DROP TABLE hold_receipt_witnesses_valid")
    await db.execute(
        "CREATE UNIQUE INDEX idx_hold_receipt_witnesses_scope_target_unique "
        "ON hold_receipt_witnesses(receipt_count)"
    )
    try:
        with pytest.raises(
            HoldCorruptStateError,
            match="cannot resolve its required scope/target conflict key",
        ):
            await store.ensure_schema()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_inactive_latch_with_retained_evidence_fails_closed(
    hold_db,
    monkeypatch,
):
    _db, store = hold_db
    monkeypatch.setattr(
        store,
        "_read_latch_row",
        AsyncMock(
            return_value=(
                "agent",
                "did:agent:kite",
                0,
                "retained-receipt",
                "retained reason",
                "did:sovereign:operator",
                "2026-08-28T00:00:00+00:00",
                2,
            )
        ),
    )

    with pytest.raises(HoldCorruptStateError, match="inactive latch"):
        await store.get_hold("agent", "did:agent:kite")


@pytest.mark.asyncio
async def test_malformed_applied_hold_replay_fails_closed(
    hold_db,
    monkeypatch,
):
    _db, store = hold_db
    monkeypatch.setattr(
        store,
        "_validate_operation_witness",
        AsyncMock(
            return_value=(
                "receipt-id",
                "poisoned-replay",
                "hold",
                "applied",
                "agent",
                "did:agent:kite",
                "investigate",
                "did:sovereign:operator",
                "2026-08-28T00:00:00+00:00",
                "",
                "",
                "",
            )
        ),
    )

    with pytest.raises(HoldCorruptStateError, match="receipt invariant"):
        await store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:kite",
            actor_id="did:sovereign:operator",
            reason="investigate",
            operation_id="poisoned-replay",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "disposition", "expected", "prior", "resulting"),
    [
        ("hold", "refused_stale", "", "prior", "prior"),
        ("hold", "already_in_state", "", "", ""),
        ("release", "applied", "expected", "other", ""),
        ("release", "already_in_state", "expected", "prior", "prior"),
        ("release", "refused_stale", "expected", "expected", "expected"),
    ],
)
async def test_impossible_receipt_state_combinations_fail_closed(
    hold_db,
    monkeypatch,
    action,
    disposition,
    expected,
    prior,
    resulting,
):
    _db, store = hold_db
    monkeypatch.setattr(
        store,
        "_validate_operation_witness",
        AsyncMock(
            return_value=(
                "receipt-id",
                "corrupt-combination",
                action,
                disposition,
                "agent",
                "did:agent:kite",
                "investigate",
                "did:sovereign:operator",
                "2026-08-28T00:00:00+00:00",
                expected,
                prior,
                resulting,
            )
        ),
    )

    with pytest.raises(HoldCorruptStateError, match="receipt invariant"):
        await store.get_receipt("corrupt-combination")


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["set", "release"])
async def test_mutations_preserve_typed_corrupt_state_error(
    hold_db,
    monkeypatch,
    operation,
):
    _db, store = hold_db
    monkeypatch.setattr(
        store,
        "_read_latch_row",
        AsyncMock(
            return_value=(
                "agent",
                "did:agent:kite",
                2,
                "receipt",
                "reason",
                "actor",
                "2026-08-28T00:00:00+00:00",
                1,
            )
        ),
    )

    with pytest.raises(HoldCorruptStateError, match="active flag"):
        if operation == "set":
            await store.set_hold(
                authority=HoldAuthority.SOVEREIGN,
                scope="agent",
                target_id="did:agent:kite",
                actor_id="did:sovereign:operator",
                reason="replace corrupt latch",
                operation_id="corrupt-set",
            )
        else:
            await store.release_hold(
                authority=HoldAuthority.SOVEREIGN,
                scope="agent",
                target_id="did:agent:kite",
                actor_id="did:sovereign:operator",
                reason="release corrupt latch",
                operation_id="corrupt-release",
                expected_hold_receipt_id="receipt",
            )


def test_package_exports_shared_hold_state_error() -> None:
    assert issubclass(HoldCorruptStateError, HoldStateError)
    assert issubclass(HoldIdempotencyConflict, HoldStateError)


@pytest.mark.asyncio
async def test_two_sqlite_workers_serialize_replacement_and_stale_release(tmp_path):
    path = tmp_path / "host.db"
    db_one = await AsyncDatabase.sqlite(str(path))
    db_two = await AsyncDatabase.sqlite(str(path))
    one = HoldStore(db_one)
    two = HoldStore(db_two)
    await asyncio.gather(one.ensure_schema(), two.ensure_schema())
    try:
        results = await asyncio.gather(
            one.set_hold(
                authority=HoldAuthority.SOVEREIGN,
                scope="agent",
                target_id="did:agent:kite",
                actor_id="did:sovereign:one",
                reason="one",
                operation_id="race-one",
            ),
            two.set_hold(
                authority=HoldAuthority.SOVEREIGN,
                scope="agent",
                target_id="did:agent:kite",
                actor_id="did:sovereign:two",
                reason="two",
                operation_id="race-two",
            ),
        )
        current = await one.get_hold("agent", "did:agent:kite")
        assert current is not None
        winner = next(item for item in results if item.current == current)
        loser = next(item for item in results if item.receipt != winner.receipt)

        stale = await two.release_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:kite",
            actor_id="did:sovereign:operator",
            reason="stale concurrent observation",
            operation_id="race-release",
            expected_hold_receipt_id=loser.receipt.receipt_id,
        )
        assert stale.receipt.disposition is HoldDisposition.REFUSED_STALE
        assert stale.current == current
    finally:
        await db_one.close()
        await db_two.close()


def _portable_hold_store(db_backend, tmp_path):
    """Build the SQL parity store with disposable, backend-neutral custody."""

    db = AsyncDatabase(db_backend)
    # This test exercises SQL portability, not production custody topology.
    # Give both parameter branches an explicit disposable sidecar so the
    # PostgreSQL case does not silently depend on an unavailable second
    # cluster while still exercising the file-evidence protocol.
    store = HoldStore(
        db,
        initialization_witness_path=tmp_path / "backend-parity.hold-initialized-v1",
    )
    return db, store


def test_postgres_portability_harness_provides_disposable_evidence(tmp_path):
    _db, store = _portable_hold_store(
        SimpleNamespace(backend_type="postgres"),
        tmp_path,
    )

    assert store._initialization_witness_path == (
        tmp_path / "backend-parity.hold-initialized-v1"
    )


def test_postgres_file_evidence_publishes_without_sqlite_custody_marker(tmp_path):
    """The accepted portability topology must not enter SQLite-only logic."""

    _db, store = _portable_hold_store(
        SimpleNamespace(backend_type="postgres"),
        tmp_path,
    )
    stable = store._history_anchor_payload_from_rows(
        [], anchor_format=_HistoryAnchorFormat.V2
    )
    next_payload = (
        b"kestrel-hold-history-v2\n1\n"
        + (b"1" * 64)
        + b"\n"
    )
    store._write_file_evidence(
        store._history_anchor_path,
        stable,
        label="test Hold history anchor",
    )
    store._stage_history_candidate(next_payload)

    store._finish_history_publication(next_payload)

    assert store._history_anchor_path.read_bytes() == next_payload
    assert store._read_history_candidate() is None
    assert store._custody_control_path is None


@pytest.mark.asyncio
async def test_postgres_file_evidence_recovers_without_sqlite_custody_marker(
    tmp_path,
    monkeypatch,
):
    """Interrupted portable publication uses its file anchor on restart."""

    _db, store = _portable_hold_store(
        SimpleNamespace(backend_type="postgres"),
        tmp_path,
    )
    # No migration rows and no receipts: an empty, un-migrated history.
    payload = store._history_anchor_payload_from_rows(
        [], anchor_format=_HistoryAnchorFormat.V1
    )
    store._write_file_evidence(
        store._history_anchor_path,
        payload,
        label="test Hold history anchor",
    )
    store._stage_history_candidate(payload)
    monkeypatch.setattr(store._db, "fetchall", AsyncMock(return_value=[]))

    await store._recover_history_publication()

    assert store._history_anchor_path.read_bytes() == payload
    assert store._read_history_candidate() is None
    assert store._custody_control_path is None


@pytest.fixture
async def portable_hold_backend(db_backend):
    """``db_backend``, with the PostgreSQL leg in a schema of its own.

    The parity store's initialization witness lives in ``tmp_path``, which is
    new every run, while a PostgreSQL test database is reused between runs and
    shared by every xdist worker (#3381). In the shared schema the second run
    finds a Hold schema with no witness and — correctly — refuses to adopt it,
    so the test passed only against a fresh database. A disposable schema
    gives each run the empty database the witness protocol requires.
    """

    if db_backend.backend_type != "postgres":
        yield db_backend
        return

    from kestrel_sovereign.storage.db.postgres import PostgresBackend

    async with disposable_postgres_schema(db_backend, "hold_parity") as schema:
        backend = PostgresBackend(with_search_path(postgres_test_url(), schema))
        await backend.connect()
        try:
            yield backend
        finally:
            await backend.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_hold_store_sql_is_backend_portable(portable_hold_backend, tmp_path):
    _db, store = _portable_hold_store(portable_hold_backend, tmp_path)
    await store.ensure_schema()
    target = "did:agent:backend-parity"
    held = await store.set_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id=target,
        actor_id="did:sovereign:operator",
        reason="backend parity",
        operation_id="hold-backend-parity",
    )
    released = await store.release_hold(
        authority=HoldAuthority.SOVEREIGN,
        scope="agent",
        target_id=target,
        actor_id="did:sovereign:operator",
        reason="backend parity complete",
        operation_id="release-backend-parity",
        expected_hold_receipt_id=held.receipt.receipt_id,
    )
    assert released.receipt.disposition is HoldDisposition.APPLIED
    assert await store.get_hold("agent", target) is None


def test_backend_switch_probe_sees_hold_state_still_in_a_hot_wal(tmp_path):
    """``immutable=1`` alone makes an active Hold latch read as absent.

    ``_sqlite_database_has_hold_schema`` is the last guard before a switch off
    SQLite: it answers "is there Hold state here that would be abandoned?".
    ``immutable=1`` tells SQLite to assume no WAL exists, so a latch that is
    committed but not yet checkpointed is invisible and the guard fails OPEN —
    it clears the switch while an agent is held.

    The sibling probe in ``validate_sqlite_hold_readiness`` already selects its
    flags from WAL presence; this asserts the two agree.
    """
    from kestrel_sovereign.hold.state import _sqlite_database_has_hold_schema

    database = tmp_path / "host-features.db"
    connection = sqlite3.connect(database)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE hold_latches (id TEXT PRIMARY KEY)")
        connection.execute("INSERT INTO hold_latches VALUES ('agent-held')")
        connection.commit()

        # Precondition: the row is committed but lives only in the sidecar.
        assert (tmp_path / "host-features.db-wal").exists(), (
            "test needs a hot WAL to mean anything"
        )
        assert _sqlite_database_has_hold_schema(database) is True, (
            "a held agent in a hot WAL must not read as 'no Hold state'"
        )

        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        connection.close()

    # And it still sees it once the WAL is folded back in.
    assert _sqlite_database_has_hold_schema(database) is True


def test_backend_switch_probe_never_creates_sidecars_in_the_audited_directory(
    tmp_path,
):
    """Neither read-only flag is right alone.

    ``immutable=1`` cannot see a hot WAL, so it reports a held agent as absent.
    ``mode=ro`` can — but it REBUILDS a missing ``-shm`` inside the directory
    this probe is auditing, which is documented as creating no diagnostic
    state and has to work on read-only media. An incomplete sidecar pair is
    refused rather than repaired, exactly as the sibling probe in
    ``validate_sqlite_hold_readiness`` refuses it.
    """
    import shutil

    from kestrel_sovereign.hold.state import (
        HoldCorruptStateError,
        _sqlite_database_has_hold_schema,
    )

    source = tmp_path / "source"
    source.mkdir()
    origin = source / "host-features.db"
    connection = sqlite3.connect(origin)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA wal_autocheckpoint=0")
        connection.execute("CREATE TABLE hold_latches (id TEXT PRIMARY KEY)")
        connection.execute("INSERT INTO hold_latches VALUES ('agent-held')")
        connection.commit()

        # A restore of only the <db>* family: the -wal survives, the -shm does not.
        restored_dir = tmp_path / "restored"
        restored_dir.mkdir()
        restored = restored_dir / "host-features.db"
        shutil.copy2(origin, restored)
        shutil.copy2(f"{origin}-wal", f"{restored}-wal")
    finally:
        connection.close()

    before = sorted(entry.name for entry in restored_dir.iterdir())
    assert f"{restored.name}-shm" not in before, "test needs a missing -shm"

    with pytest.raises(HoldCorruptStateError, match="incomplete live WAL sidecar"):
        _sqlite_database_has_hold_schema(restored)

    after = sorted(entry.name for entry in restored_dir.iterdir())
    assert after == before, (
        f"the audit probe wrote into the directory it audits: "
        f"{sorted(set(after) - set(before))}"
    )


# An unused schema left without initialization evidence (#3287).
#
# Recorded verbatim from the production host database that refused every boot
# on 2026-09-11. Pre-release Hold code created these tables and the witness
# migration marker in the real host database, and predated the external
# witness, anchor, and custody marker, so it wrote none of them. The named
# unique indexes current code creates are absent too.
_PRERELEASE_HOLD_SCHEMA = (
    "CREATE TABLE hold_latches (scope TEXT NOT NULL, target_id TEXT NOT NULL, "
    "active INTEGER NOT NULL DEFAULT 0, hold_receipt_id TEXT NOT NULL DEFAULT '', "
    "reason TEXT NOT NULL DEFAULT '', actor_id TEXT NOT NULL DEFAULT '', "
    "set_at TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0, "
    "PRIMARY KEY (scope, target_id), CHECK (scope IN ('host', 'agent')), "
    "CHECK (scope <> 'host' OR target_id = 'host'), CHECK (active IN (0, 1)), "
    "CHECK (revision >= 0))",
    "CREATE TABLE hold_receipts (receipt_id TEXT NOT NULL PRIMARY KEY, "
    "operation_id TEXT NOT NULL UNIQUE, action TEXT NOT NULL, "
    "disposition TEXT NOT NULL, scope TEXT NOT NULL, target_id TEXT NOT NULL, "
    "reason TEXT NOT NULL DEFAULT '', actor_id TEXT NOT NULL, "
    "occurred_at TEXT NOT NULL, expected_hold_receipt_id TEXT NOT NULL DEFAULT '', "
    "prior_hold_receipt_id TEXT NOT NULL DEFAULT '', "
    "resulting_hold_receipt_id TEXT NOT NULL DEFAULT '', "
    "CHECK (action IN ('hold', 'release')), "
    "CHECK (disposition IN ('applied', 'already_in_state', 'refused_stale')), "
    "CHECK (scope IN ('host', 'agent')), "
    "CHECK (scope <> 'host' OR target_id = 'host'))",
    "CREATE INDEX idx_hold_receipts_target "
    "ON hold_receipts(scope, target_id, occurred_at, receipt_id)",
    "CREATE TABLE hold_receipt_witnesses (scope TEXT NOT NULL, "
    "target_id TEXT NOT NULL, receipt_count INTEGER NOT NULL DEFAULT 0, "
    "PRIMARY KEY (scope, target_id), CHECK (scope IN ('host', 'agent')), "
    "CHECK (scope <> 'host' OR target_id = 'host'), CHECK (receipt_count >= 0))",
    "CREATE TABLE hold_receipt_content_witnesses (receipt_id TEXT NOT NULL "
    "PRIMARY KEY, scope TEXT NOT NULL, target_id TEXT NOT NULL, "
    "receipt_digest TEXT NOT NULL, CHECK (scope IN ('host', 'agent')), "
    "CHECK (scope <> 'host' OR target_id = 'host'))",
    "CREATE INDEX idx_hold_receipt_content_witnesses_target "
    "ON hold_receipt_content_witnesses(scope, target_id)",
    "CREATE TABLE hold_operation_witnesses (operation_id TEXT NOT NULL "
    "PRIMARY KEY, receipt_id TEXT NOT NULL UNIQUE)",
    "CREATE TABLE hold_schema_migrations (name TEXT NOT NULL PRIMARY KEY)",
)

# One row that makes each table evidence Hold may have been in force.
_ONE_RECORDED_ROW = {
    "hold_latches": (
        "INSERT INTO hold_latches (scope, target_id) VALUES ('host', 'host')"
    ),
    "hold_receipts": (
        "INSERT INTO hold_receipts (receipt_id, operation_id, action, "
        "disposition, scope, target_id, actor_id, occurred_at) VALUES "
        "('receipt-1', 'operation-1', 'hold', 'applied', 'host', 'host', "
        "'did:sovereign:operator', '2026-09-01T00:00:00+00:00')"
    ),
    "hold_receipt_witnesses": (
        "INSERT INTO hold_receipt_witnesses (scope, target_id, receipt_count) "
        "VALUES ('host', 'host', 1)"
    ),
    "hold_receipt_content_witnesses": (
        "INSERT INTO hold_receipt_content_witnesses (receipt_id, scope, "
        "target_id, receipt_digest) VALUES ('receipt-1', 'host', 'host', "
        "'" + "0" * 64 + "')"
    ),
    "hold_operation_witnesses": (
        "INSERT INTO hold_operation_witnesses (operation_id, receipt_id) "
        "VALUES ('operation-1', 'receipt-1')"
    ),
}


async def _leave_prerelease_hold_schema(database: Path, *extra: str) -> None:
    """Write what the pre-release code left: tables and a marker, no evidence."""

    database.parent.mkdir(mode=0o700, exist_ok=True)
    db = await AsyncDatabase.sqlite(str(database))
    try:
        for statement in _PRERELEASE_HOLD_SCHEMA:
            await db.execute(statement)
        await db.execute(
            "INSERT INTO hold_schema_migrations (name) VALUES (?)",
            (_WITNESS_BACKFILL,),
        )
        for statement in extra:
            await db.execute(statement)
    finally:
        await db.close()
    # Production host databases are private; readiness refuses anything else.
    for member in database.parent.glob(f"{database.name}*"):
        member.chmod(0o600)


def _hold_state_warnings(caplog) -> list[str]:
    """Every WARNING the Hold state module logged, whatever it says.

    Asserting on the adoption message's own wording would let a revert that
    restores the old wording along with the old position pass.
    """

    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "kestrel_sovereign.hold.state"
        and record.levelno >= logging.WARNING
    ]


def _hold_index_names(database: Path) -> set[str]:
    # mode=ro alone would create the -shm of a stopped database, which the
    # readiness check under test then reads as a live host.
    live = Path(f"{database}-wal").exists()
    flags = "mode=ro" if live else "mode=ro&immutable=1"
    with contextlib.closing(
        sqlite3.connect(f"{database.as_uri()}?{flags}", uri=True)
    ) as connection:
        return {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' "
                "AND tbl_name LIKE 'hold_%'"
            )
        }


@pytest.mark.asyncio
async def test_host_boot_adopts_unused_schema_left_without_evidence(
    tmp_path,
    caplog,
):
    """The state that wedged production is a first bootstrap, not lost custody.

    No latch, receipt, or witness was ever recorded and no custody marker
    proves an earlier initialization, so there is no Hold to protect. Boot
    completes the bootstrap, the doctor predicts that, and the adopted store
    then behaves like any other.
    """

    database = tmp_path / "host-data" / "host-features.db"
    await _leave_prerelease_hold_schema(database)
    assert "idx_hold_latches_scope_target_unique" not in _hold_index_names(database)

    assert validate_sqlite_hold_readiness(database) == ()

    with caplog.at_level(logging.WARNING, logger="kestrel_sovereign.hold.state"):
        context = await build_host_context(db_path=str(database))
    try:
        assert context.hold_store is not None, context.backend_error
        assert await context.hold_store.read_boot_state() == ()
        assert "completed them as a first bootstrap" in caplog.text
        assert hold_initialization_witness_path(database).exists()
        assert hold_history_anchor_path(database).exists()
        assert hold_sqlite_custody_marker_path(database).exists()
        assert "idx_hold_latches_scope_target_unique" in _hold_index_names(
            database
        )
        mutation = await context.hold_store.set_hold(
            authority=HoldAuthority.SOVEREIGN,
            scope="agent",
            target_id="did:agent:after-adoption",
            actor_id="did:sovereign:operator",
            reason="adopted store records Hold",
            operation_id="hold-after-adoption",
        )
    finally:
        await close_host_context_resources(context)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="kestrel_sovereign.hold.state"):
        reopened = await build_host_context(db_path=str(database))
    try:
        assert reopened.hold_store is not None, reopened.backend_error
        assert await reopened.hold_store.read_boot_state() == (mutation.current,)
        assert _hold_state_warnings(caplog) == []
    finally:
        await close_host_context_resources(reopened)


@pytest.mark.asyncio
@pytest.mark.parametrize("table", sorted(_ONE_RECORDED_ROW))
async def test_schema_without_evidence_that_recorded_a_row_is_refused(
    tmp_path,
    caplog,
    table,
):
    """Any recorded row may be Hold history, so boot and doctor both refuse."""

    database = tmp_path / "host-data" / "host-features.db"
    await _leave_prerelease_hold_schema(database, _ONE_RECORDED_ROW[table])
    reason = rf"witness is missing for an initialized schema\..*{table} holds 1 row"

    with pytest.raises(HoldCorruptStateError, match=reason):
        validate_sqlite_hold_readiness(database)

    with caplog.at_level(logging.WARNING, logger="kestrel_sovereign.hold.state"):
        context = await build_host_context(db_path=str(database))
    try:
        assert context.hold_store is None
        assert f"{table} holds 1 row" in context.backend_error
        assert _hold_state_warnings(caplog) == []
    finally:
        await close_host_context_resources(context)
    assert not hold_initialization_witness_path(database).exists()


@pytest.mark.asyncio
async def test_empty_schema_is_refused_when_custody_proves_initialization(
    tmp_path,
    caplog,
):
    """Empty tables beside a custody marker are erased evidence, not a first boot."""

    database = tmp_path / "host-data" / "host-features.db"
    database.parent.mkdir(mode=0o700)
    first = await build_host_context(db_path=str(database))
    assert first.hold_store is not None, first.backend_error
    await close_host_context_resources(first)
    hold_initialization_witness_path(database).unlink()
    hold_history_anchor_path(database).unlink()
    assert hold_sqlite_custody_marker_path(database).exists()
    reason = "custody marker proves an earlier initialization"

    with pytest.raises(HoldCorruptStateError, match=reason):
        validate_sqlite_hold_readiness(database)

    with caplog.at_level(logging.WARNING, logger="kestrel_sovereign.hold.state"):
        context = await build_host_context(db_path=str(database))
    try:
        assert context.hold_store is None
        assert reason in context.backend_error
        assert _hold_state_warnings(caplog) == []
    finally:
        await close_host_context_resources(context)


@pytest.mark.asyncio
async def test_empty_schema_with_an_unknown_migration_is_refused(
    tmp_path,
    caplog,
):
    """A migration this code does not know came from a release it cannot judge."""

    database = tmp_path / "host-data" / "host-features.db"
    await _leave_prerelease_hold_schema(
        database,
        "INSERT INTO hold_schema_migrations (name) VALUES ('hold_state_v9')",
    )
    reason = "unknown migration 'hold_state_v9'"

    with pytest.raises(HoldCorruptStateError, match=reason):
        validate_sqlite_hold_readiness(database)

    with caplog.at_level(logging.WARNING, logger="kestrel_sovereign.hold.state"):
        context = await build_host_context(db_path=str(database))
    try:
        assert context.hold_store is None
        assert reason in context.backend_error
        assert _hold_state_warnings(caplog) == []
    finally:
        await close_host_context_resources(context)


@pytest.mark.asyncio
async def test_refusal_after_adoption_does_not_claim_a_completed_bootstrap(
    tmp_path,
    caplog,
):
    """A boot that adopts and then refuses must not log that it completed one.

    The staged history candidate is refused after the adoption decision is
    taken, and an operator greps that WARNING to tell a cleared wedge from a
    host that is still down.
    """

    database = tmp_path / "host-data" / "host-features.db"
    await _leave_prerelease_hold_schema(database)
    candidate = Path(f"{hold_history_anchor_path(database)}.pending")
    candidate.write_bytes(b"kestrel-hold-history-v1\n0\n" + b"0" * 64 + b"\n")
    candidate.chmod(0o600)

    with caplog.at_level(logging.WARNING, logger="kestrel_sovereign.hold.state"):
        context = await build_host_context(db_path=str(database))
    try:
        assert context.hold_store is None
        assert "publication exists without initialized schema" in (
            context.backend_error
        )
        assert _hold_state_warnings(caplog) == []
    finally:
        await close_host_context_resources(context)
    assert not hold_initialization_witness_path(database).exists()


@pytest.mark.asyncio
async def test_unused_schema_without_its_migration_table_is_adopted(tmp_path):
    """A partial unused schema records nothing either, so boot completes it."""

    database = tmp_path / "host-data" / "host-features.db"
    database.parent.mkdir(mode=0o700, exist_ok=True)
    db = await AsyncDatabase.sqlite(str(database))
    try:
        for statement in _PRERELEASE_HOLD_SCHEMA:
            if "hold_schema_migrations" not in statement:
                await db.execute(statement)
    finally:
        await db.close()
    for member in database.parent.glob(f"{database.name}*"):
        member.chmod(0o600)

    assert validate_sqlite_hold_readiness(database) == ()

    context = await build_host_context(db_path=str(database))
    try:
        assert context.hold_store is not None, context.backend_error
        assert await context.hold_store.read_boot_state() == ()
        assert hold_initialization_witness_path(database).exists()
    finally:
        await close_host_context_resources(context)


def test_backend_without_custody_marker_still_refuses_unused_schema():
    """PostgreSQL Hold keeps no marker that proves it was never initialized."""

    snapshot = HoldDatabaseSnapshot(
        existing_tables=frozenset(_HOLD_SCHEMA_TABLES),
        migration_rows=((_WITNESS_BACKFILL,),),
    )

    with pytest.raises(
        HoldCorruptStateError,
        match="keeps no independent evidence that Hold was never initialized",
    ):
        validate_postgres_hold_readiness_snapshot(
            snapshot=snapshot,
            evidence_rows=[],
        )


class _SqlStateError(Exception):
    def __init__(self, message: str, sqlstate: str) -> None:
        super().__init__(message)
        self.sqlstate = sqlstate


class _FailingIdentityBackend:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def fetch_all(self, _query, *_params):
        raise self.error


@pytest.mark.asyncio
async def test_cluster_identity_reports_missing_execute_only_for_42501():
    """#4531: insufficient_privilege is the one grant failure."""

    from kestrel_sovereign.hold.state import (
        HoldStateError,
        _read_raw_postgres_cluster_identity,
    )
    from kestrel_sovereign.storage.db.interface import QueryError

    try:
        raise _SqlStateError("permission denied for function", "42501")
    except _SqlStateError as inner:
        wrapped = QueryError("Query failed")
        wrapped.__cause__ = inner

    with pytest.raises(HoldStateError) as raised:
        await _read_raw_postgres_cluster_identity(
            _FailingIdentityBackend(wrapped), label="evidence"
        )

    assert "requires EXECUTE on pg_catalog.pg_control_system()" in str(
        raised.value
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "named"),
    [
        (_SqlStateError("terminating connection", "57P01"), "SQLSTATE 57P01"),
        (_SqlStateError("canceling statement", "57014"), "SQLSTATE 57014"),
        (ConnectionResetError("secret-host:5432 reset"), "ConnectionResetError"),
    ],
)
async def test_cluster_identity_names_other_failures_without_driver_text(
    error, named
):
    from kestrel_sovereign.hold.state import (
        HoldStateError,
        _read_raw_postgres_cluster_identity,
    )

    with pytest.raises(HoldStateError) as raised:
        await _read_raw_postgres_cluster_identity(
            _FailingIdentityBackend(error), label="primary"
        )

    message = str(raised.value)
    assert "requires EXECUTE" not in message
    assert "the identity query failed" in message
    assert named in message
    assert "secret-host" not in message
    assert raised.value.__cause__ is error
