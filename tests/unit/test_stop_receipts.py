"""Durability and fail-closed evidence gates for cooperative Stop (#3152)."""

import asyncio
import json
from dataclasses import replace
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock

import pytest

from kestrel_sovereign.agent.request_lifecycle import (
    RequestCompletionDisposition,
)
from kestrel_sovereign.stop import (
    AuthoritativeStopDescendant,
    CancellationAuthority,
    CooperativeStopTarget,
    DistributedStopTicket,
    StopCleanupRegistry,
    StopDisposition,
    StopDoor,
    StopOperationClaim,
    StopOutcome,
    StopReceipt,
    StopReceiptConflict,
    StopReceiptCorruptError,
    StopReceiptStore,
    StopRequest,
    StopScope,
)
from kestrel_sovereign.stop.receipt import opaque_stop_identifier
from tests.utils.virtual_clock import await_within_hang_guard, pinned_loop_clock


class _EndpointReplayStore:
    def __init__(self):
        self.request = None
        self.receipt = None

    async def load(self, request):
        if self.receipt is None:
            return None
        assert request == self.request
        return self.receipt

    async def persist(self, request, outcomes, **_kwargs):
        receipt_id = f"receipt-{request.correlation_id}"
        self.request = request
        self.receipt = StopReceipt(
            receipt_id=receipt_id,
            operation_id=request.correlation_id,
            request_fingerprint="test-fingerprint",
            scope=request.scope.value,
            actor_id=request.actor_id,
            requested_target=request.target,
            target_agent_id=request.target_agent_id,
            reason=request.reason,
            cascade=request.cascade,
            occurred_at="2026-08-28T00:00:00+00:00",
            turn_id=request.turn_id,
            span_id=request.span_id,
            trace_id=request.trace_id,
            outcomes=tuple(
                replace(outcome, receipt_id=receipt_id) for outcome in outcomes
            ),
        )
        return self.receipt


def _request(
    *,
    correlation_id: str | None = None,
    reason: str = "unsafe loop",
    span_id: str | None = None,
    trace_id: str | None = None,
):
    return StopRequest(
        scope=StopScope.TURN,
        target="turn-7",
        target_agent_id="did:test:agent",
        actor_id="did:test:operator",
        reason=reason,
        cascade=False,
        correlation_id=correlation_id or f"stop-{uuid4()}",
        span_id=span_id,
        trace_id=trace_id,
    )


def _outcomes(
    request: StopRequest,
    disposition: StopDisposition = StopDisposition.STOPPED,
):
    return (
        StopOutcome(
            scope=request.scope,
            requested_target=request.target,
            resolved_target="agent-runtime-7",
            agent_id="did:test:agent",
            disposition=disposition,
            correlation_id=request.correlation_id,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_receipt_store_roundtrips_exact_evidence_on_available_backends(
    db_backend,
):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    store = StopReceiptStore(AsyncDatabase(db_backend))
    await store.ensure_schema()
    request = _request(
        span_id="0123456789abcdef",
        trace_id="0123456789abcdef0123456789abcdef",
    )

    receipt = await store.persist(request, _outcomes(request), door=StopDoor.AGENT)
    replay = await store.load(request)

    assert replay == receipt
    assert receipt.operation_id == request.correlation_id
    assert receipt.actor_id == request.actor_id
    assert receipt.reason == request.reason
    assert receipt.turn_id == opaque_stop_identifier("target", request.target)
    assert receipt.span_id == request.span_id
    assert receipt.trace_id == request.trace_id
    assert receipt.occurred_at
    assert receipt.outcomes[0].receipt_id == receipt.receipt_id
    assert receipt.outcomes[0].disposition is StopDisposition.STOPPED


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_operation_binding_is_first_sight_on_available_backends(db_backend):
    """``bind_operation`` fixes an operation's request; claim honors it (#3169)."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = AsyncDatabase(db_backend)
    store = StopReceiptStore(db)
    await store.ensure_schema()
    first = _request()
    changed = replace(first, reason="a different request")

    await store.bind_operation(first)
    await store.bind_operation(first)
    with pytest.raises(StopReceiptConflict):
        await store.bind_operation(changed)
    with pytest.raises(StopReceiptConflict):
        await store.claim(changed)

    claim = await store.claim(first)
    receipt = await store.persist(first, _outcomes(first), claim_id=claim.claim_id, door=StopDoor.AGENT)
    assert await store.load(first) == receipt
    # Only the fingerprint is stored, under the blinded operation identity.
    rows = await db.fetchall(
        "SELECT operation_id, request_fingerprint FROM stop_operation_bindings "
        "WHERE operation_id = ?",
        (opaque_stop_identifier("operation", first.correlation_id),),
    )
    assert len(rows) == 1
    assert first.correlation_id not in rows[0][0]
    assert rows[0][1] == receipt.request_fingerprint


@pytest.mark.asyncio
async def test_acknowledged_turn_stop_is_queryable_by_durable_target(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-target.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        acknowledged = _request(correlation_id="acknowledged-turn-stop")
        unreachable = replace(
            _request(correlation_id="unreachable-turn-stop"),
            target="turn-unreachable",
            turn_id="turn-unreachable",
        )
        await store.persist(acknowledged, _outcomes(acknowledged), door=StopDoor.AGENT)
        await store.persist(
            unreachable,
            _outcomes(unreachable, StopDisposition.UNREACHABLE),
            door=StopDoor.AGENT,
        )

        assert await store.has_acknowledged_turn_stop(
            "did:test:agent", "turn-7"
        )
        assert not await store.has_acknowledged_turn_stop(
            "did:test:agent", "turn-unreachable"
        )
        assert not await store.has_acknowledged_turn_stop(
            "did:test:other", "turn-7"
        )
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_opaque_stop_identities_are_blinded_in_claims_and_receipts(tmp_path):
    """Caller retry/turn IDs remain usable without a plaintext footprint."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-blinded-ids.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        request = replace(
            _request(correlation_id="private correlation: patient@example.test"),
            target="private turn: diagnosis-123",
            turn_id="private turn: diagnosis-123",
        )

        claim = await store.claim(request)
        assert claim is not None
        claim_rows = await db.fetchall(
            "SELECT operation_id FROM stop_operation_claims"
        )
        assert len(claim_rows) == 1
        assert request.correlation_id not in claim_rows[0][0]

        receipt = await store.persist(
            request,
            _outcomes(request),
            claim_id=claim.claim_id,
            door=StopDoor.AGENT,
        )
        header = await db.fetchone(
            "SELECT operation_id, requested_target, turn_id "
            "FROM stop_receipts WHERE receipt_id = ?",
            (receipt.receipt_id,),
        )
        outcomes = await db.fetchall(
            "SELECT resolved_target, agent_id FROM stop_receipt_outcomes "
            "WHERE receipt_id = ?",
            (receipt.receipt_id,),
        )
        durable_text = json.dumps([header, outcomes])
        assert request.correlation_id not in durable_text
        assert request.target not in durable_text
        assert await store.load(request) == receipt
        assert receipt.operation_id == request.correlation_id
        assert receipt.requested_target == request.target
        assert receipt.turn_id == opaque_stop_identifier(
            "target", request.turn_id
        )
        assert receipt.outcomes[0].correlation_id == request.correlation_id
        assert receipt.outcomes[0].requested_target == request.target
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_public_turn_receipt_blinds_remapped_private_request_id(tmp_path):
    """A public turn address must not persist its private execution address."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-remapped-id.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        private_request_id = "private request: patient@example.test"
        request = replace(
            _request(correlation_id="public-turn-remap"),
            target="public-turn",
            target_is_turn_id=True,
            turn_id="public-turn",
        )
        outcome = replace(
            _outcomes(request)[0],
            requested_target=request.target,
            resolved_target=private_request_id,
        )

        receipt = await store.persist(request, (outcome,), door=StopDoor.AGENT)
        rows = await db.fetchall(
            "SELECT resolved_target, agent_id FROM stop_receipt_outcomes "
            "WHERE receipt_id = ?",
            (receipt.receipt_id,),
        )

        assert private_request_id not in json.dumps(rows)
        assert receipt.outcomes[0].resolved_target != private_request_id
        assert receipt.outcomes[0].resolved_target.startswith("sha256:")
        assert await store.load(request) == receipt
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_receipt_survives_sqlite_connection_restart(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    path = tmp_path / "stop-restart.db"
    first_db = await AsyncDatabase.sqlite(str(path))
    first = StopReceiptStore(first_db)
    await first.ensure_schema()
    request = _request()
    written = await first.persist(request, _outcomes(request), door=StopDoor.AGENT)
    await first_db.close()

    second_db = await AsyncDatabase.sqlite(str(path))
    try:
        second = StopReceiptStore(second_db)
        await second.ensure_schema()
        assert await second.load(request) == written
    finally:
        await second_db.close()


@pytest.mark.asyncio
async def test_cascade_persists_one_ordered_outcome_per_target_across_restart(
    tmp_path,
):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    path = tmp_path / "cascade-stop-restart.db"
    first_db = await AsyncDatabase.sqlite(str(path))
    first_store = StopReceiptStore(first_db)
    await first_store.ensure_schema()
    request = StopRequest(
        scope=StopScope.AGENT,
        actor_id="did:test:operator",
        target="root",
        correlation_id="durable-cascade-stop",
    )

    def target(address: str, disposition: StopDisposition):
        async def cancel(_request):
            return disposition

        return CooperativeStopTarget(address, f"did:test:{address}", cancel)

    resolve = AsyncMock(
        return_value=[
            AuthoritativeStopDescendant("child", "did:test:child"),
            AuthoritativeStopDescendant("grandchild", "did:test:grandchild"),
            AuthoritativeStopDescendant("unloaded", "did:test:unloaded"),
        ]
    )
    first_authority = CancellationAuthority(
        lambda: (
            target("root", StopDisposition.STOPPED),
            target("child", StopDisposition.ALREADY_COMPLETE),
            target("grandchild", StopDisposition.REFUSED),
        ),
        cleanup_registry=StopCleanupRegistry(),
        receipt_store=first_store,
        descendant_resolver=resolve,
        door=StopDoor.AGENT,
    )
    written = await first_authority.stop(request)
    assert [outcome.resolved_target for outcome in written] == [
        "root",
        "did:test:child",
        "did:test:grandchild",
        "did:test:unloaded",
    ]
    rows = await first_db.fetchall(
        "SELECT ordinal FROM stop_receipt_outcomes "
        "WHERE receipt_id = ? ORDER BY ordinal",
        (written[0].receipt_id,),
    )
    assert rows == [(0,), (1,), (2,), (3,)]
    resolve.assert_awaited_once_with("did:test:root")
    await first_db.close()

    second_db = await AsyncDatabase.sqlite(str(path))
    try:
        second_store = StopReceiptStore(second_db)
        await second_store.ensure_schema()
        inventory = MagicMock(
            side_effect=AssertionError("durable replay read live inventory")
        )
        descendants = AsyncMock(
            side_effect=AssertionError("durable replay rebuilt lineage")
        )
        replay = await CancellationAuthority(
            inventory,
            cleanup_registry=StopCleanupRegistry(),
            receipt_store=second_store,
            descendant_resolver=descendants,
            door=StopDoor.AGENT,
        ).stop(request)

        assert replay == written
        inventory.assert_not_called()
        descendants.assert_not_awaited()
    finally:
        await second_db.close()


@pytest.mark.asyncio
async def test_exact_replay_preserves_original_durable_outcome(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-replay.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        request = _request()
        original = await store.persist(request, _outcomes(request), door=StopDoor.AGENT)

        replay = await store.persist(
            request,
            _outcomes(request, StopDisposition.ALREADY_COMPLETE),
            door=StopDoor.AGENT,
        )

        assert replay == original
        assert replay.outcomes[0].disposition is StopDisposition.STOPPED
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_exact_replay_does_not_depend_on_changed_live_inventory():
    request = _request()
    store = _EndpointReplayStore()
    receipt = await store.persist(request, _outcomes(request), door=StopDoor.AGENT)
    inventory = MagicMock(side_effect=AssertionError("inventory is no longer live"))
    authority = CancellationAuthority(
        inventory,
        cleanup_registry=StopCleanupRegistry(),
        receipt_store=store,
        door=StopDoor.AGENT,
    )

    replay = await authority.stop(request)

    assert replay == receipt.outcomes
    inventory.assert_not_called()


@pytest.mark.asyncio
async def test_exact_retry_preserves_first_transport_trace_evidence(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-trace-retry.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        first = _request(
            correlation_id="same-stop-operation",
            span_id="1111111111111111",
            trace_id="11111111111111111111111111111111",
        )
        written = await store.persist(first, _outcomes(first), door=StopDoor.AGENT)
        retry = _request(
            correlation_id=first.correlation_id,
            span_id="2222222222222222",
            trace_id="22222222222222222222222222222222",
        )

        replay = await store.load(retry)
        stored_turn_id = await db.fetchval(
            "SELECT turn_id FROM stop_receipts WHERE receipt_id = ?",
            (written.receipt_id,),
        )

        assert replay == written
        assert replay.turn_id == stored_turn_id
        assert replay.turn_id != retry.turn_id
        assert replay.span_id == first.span_id
        assert replay.trace_id == first.trace_id
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_request_id_retry_replays_after_inferred_turn_index_is_gone(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-turn-correlation-retry.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        first = StopRequest(
            scope=StopScope.TURN,
            actor_id="did:test:operator",
            target="request-private",
            target_agent_id="did:test:agent",
            correlation_id="same-request-id-stop",
            turn_id="turn-visible-while-live",
            target_is_turn_id=False,
        )
        written = await store.persist(first, _outcomes(first), door=StopDoor.AGENT)
        retry = replace(first, turn_id=None)

        loaded = await store.load(retry)
        replayed = await store.persist(
            retry,
            _outcomes(retry, StopDisposition.ALREADY_COMPLETE),
            door=StopDoor.AGENT,
        )

        assert loaded is not None
        assert loaded.receipt_id == written.receipt_id
        assert loaded.outcomes == written.outcomes
        assert replayed.receipt_id == written.receipt_id
        assert replayed.outcomes == written.outcomes
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_operation_reuse_for_different_request_fails_closed(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-conflict.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        operation = f"stop-{uuid4()}"
        first = _request(correlation_id=operation)
        await store.persist(first, _outcomes(first), door=StopDoor.AGENT)
        conflicting = _request(
            correlation_id=operation,
            reason="different operation",
        )

        with pytest.raises(StopReceiptConflict):
            await store.load(conflicting)

        target_conflict = StopRequest(
            scope=StopScope.TURN,
            actor_id=first.actor_id,
            target="different-target",
            target_agent_id=first.target_agent_id,
            reason=first.reason,
            cascade=first.cascade,
            correlation_id=operation,
            turn_id="different-target",
        )
        with pytest.raises(StopReceiptConflict):
            await store.load(target_conflict)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_request_fingerprint_cannot_bless_a_corrupt_receipt_header(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-corrupt-header.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        request = _request()
        receipt = await store.persist(request, _outcomes(request), door=StopDoor.AGENT)
        await db.execute(
            "UPDATE stop_receipts SET actor_id = ? WHERE receipt_id = ?",
            ("did:test:forged", receipt.receipt_id),
        )

        with pytest.raises(StopReceiptCorruptError, match="header"):
            await store.load(request)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_initialize_and_shutdown_host_owned_receipt_store(
    tmp_path,
    monkeypatch,
):
    from fastapi import FastAPI

    from kestrel_sovereign import server
    from kestrel_sovereign.host_features import storage

    path = tmp_path / "host-stop-receipts.db"
    monkeypatch.setattr(storage, "prepare_host_database", lambda: path)
    monkeypatch.setattr(
        storage, "validate_sqlite_family_private", lambda _path, **_label: None
    )
    app = FastAPI()

    await server._initialize_stop_receipts(app)

    assert isinstance(app.state.stop_receipt_store, StopReceiptStore)
    assert app.state.stop_receipt_store_error == ""
    db = app.state.stop_receipt_db
    close = AsyncMock(wraps=db.close)
    db.close = close

    await server._shutdown_stop_receipts(app)

    close.assert_awaited_once()
    assert app.state.stop_receipt_store is None
    assert app.state.stop_receipt_db is None


@pytest.mark.asyncio
async def test_initialize_receipts_uses_bounded_dedicated_postgres_pool(
    tmp_path,
    monkeypatch,
):
    from fastapi import FastAPI

    from kestrel_sovereign import server
    from kestrel_sovereign.host_features import storage
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "postgres-double.db"))
    create = AsyncMock(return_value=db)
    postgres = AsyncMock(return_value=db)
    prepare = MagicMock(side_effect=AssertionError("SQLite path must not open"))
    monkeypatch.setenv("KESTREL_DB_BACKEND", "postgres")
    monkeypatch.setenv("KESTREL_DATABASE_URL", "postgresql://shared/stop")
    monkeypatch.setattr(AsyncDatabase, "create", create)
    monkeypatch.setattr(AsyncDatabase, "postgres", postgres)
    monkeypatch.setattr(storage, "prepare_host_database", prepare)
    app = FastAPI()

    try:
        await server._initialize_stop_receipts(app)

        create.assert_awaited_once_with(
            {
                "backend": "postgres",
                "dsn": "postgresql://shared/stop",
                "min_pool_size": 1,
                "max_pool_size": 1,
            }
        )
        postgres.assert_not_awaited()
        prepare.assert_not_called()
        assert isinstance(app.state.stop_receipt_store, StopReceiptStore)
    finally:
        await server._shutdown_stop_receipts(app)


@pytest.mark.asyncio
async def test_receipt_store_startup_failure_prevents_host_readiness(
    monkeypatch,
):
    from fastapi import FastAPI

    from kestrel_sovereign import server
    from kestrel_sovereign.host_features import storage

    def fail_prepare():
        raise RuntimeError("host store unavailable")

    monkeypatch.setattr(storage, "prepare_host_database", fail_prepare)
    app = FastAPI()

    with pytest.raises(
        RuntimeError, match="Durable Stop evidence failed to initialize"
    ):
        await server._initialize_stop_receipts(app)

    assert app.state.stop_receipt_store is None
    assert app.state.stop_receipt_db is None
    assert app.state.stop_receipt_store_error == "RuntimeError"


@pytest.mark.asyncio
async def test_teardown_retires_a_failed_startup_error(monkeypatch):
    """A failed startup's error must not outlive the lifespan that owned it.

    ``server.app`` is reused across lifespans in one process. Before #3286 a
    lifespan whose Stop evidence failed to open left its error behind, and a
    later request served without that lifespan got ``503
    stop_evidence_unavailable`` for a failure that was not its own.
    """
    from fastapi import FastAPI

    from kestrel_sovereign import server
    from kestrel_sovereign.host_features import storage

    def fail_prepare():
        raise RuntimeError("host store unavailable")

    monkeypatch.setattr(storage, "prepare_host_database", fail_prepare)
    app = FastAPI()

    with pytest.raises(RuntimeError):
        await server._initialize_stop_receipts(app)
    assert app.state.stop_receipt_store_error == "RuntimeError"

    await server._shutdown_stop_receipts(app)

    assert app.state.stop_receipt_store_error == ""


@pytest.mark.asyncio
async def test_receipt_store_startup_cancellation_closes_unpublished_database(
    monkeypatch,
):
    from fastapi import FastAPI

    from kestrel_sovereign import server
    from kestrel_sovereign.host_features import storage
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    schema_started = asyncio.Event()
    db = MagicMock()
    db.close = AsyncMock()

    async def blocked_schema(_store):
        schema_started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(AsyncDatabase, "sqlite", AsyncMock(return_value=db))
    monkeypatch.setattr(StopReceiptStore, "ensure_schema", blocked_schema)
    monkeypatch.setattr(storage, "prepare_host_database", lambda: "/tmp/stop.db")
    monkeypatch.setattr(
        storage, "validate_sqlite_family_private", lambda _path: None
    )
    app = FastAPI()

    startup = asyncio.create_task(server._initialize_stop_receipts(app))
    await asyncio.wait_for(schema_started.wait(), timeout=1)
    startup.cancel()

    with pytest.raises(asyncio.CancelledError):
        await startup

    db.close.assert_awaited_once()
    assert app.state.stop_receipt_store is None
    assert app.state.stop_receipt_db is None
    assert app.state.stop_receipt_store_error == "CancelledError"


@pytest.mark.asyncio
async def test_concurrent_exact_writers_return_one_receipt(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    path = tmp_path / "stop-race.db"
    first_db = await AsyncDatabase.sqlite(str(path))
    second_db = await AsyncDatabase.sqlite(str(path))
    try:
        first = StopReceiptStore(first_db)
        second = StopReceiptStore(second_db)
        await first.ensure_schema()
        request = _request()
        one, two = await asyncio.gather(
            first.persist(request, _outcomes(request), door=StopDoor.AGENT),
            second.persist(request, _outcomes(request), door=StopDoor.AGENT),
        )

        assert one.receipt_id == two.receipt_id
        rows = await first_db.fetchall(
            "SELECT receipt_id, operation_id FROM stop_receipts"
        )
        assert len(rows) == 1
        assert rows[0][0] == one.receipt_id
        assert rows[0][1] != request.correlation_id
    finally:
        await first_db.close()
        await second_db.close()


@pytest.mark.asyncio
async def test_partial_host_fanout_persists_every_exact_target_outcome(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-partial-fanout.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        request = StopRequest(
            scope=StopScope.HOST,
            actor_id="did:test:operator",
            reason="fleet loop",
            correlation_id="partial-fanout",
        )
        outcomes = tuple(
            StopOutcome(
                scope=StopScope.HOST,
                requested_target=None,
                resolved_target=target,
                agent_id=f"did:test:{target}",
                disposition=disposition,
                correlation_id=request.correlation_id,
                detail=detail,
            )
            for target, disposition, detail in (
                ("alpha", StopDisposition.STOPPED, None),
                ("bravo", StopDisposition.ALREADY_COMPLETE, "already done"),
                ("charlie", StopDisposition.UNREACHABLE, "timed out"),
                ("delta", StopDisposition.REFUSED, "policy refusal"),
            )
        )

        written = await store.persist(request, outcomes, door=StopDoor.AGENT)
        replay = await store.load(request)

        assert replay == written
        assert [outcome.resolved_target for outcome in replay.outcomes] == [
            "alpha",
            "bravo",
            "charlie",
            "delta",
        ]
        assert [outcome.disposition for outcome in replay.outcomes] == [
            StopDisposition.STOPPED,
            StopDisposition.ALREADY_COMPLETE,
            StopDisposition.UNREACHABLE,
            StopDisposition.REFUSED,
        ]
        assert {outcome.receipt_id for outcome in replay.outcomes} == {
            replay.receipt_id
        }
        assert replay.outcomes[2].detail == "timed out"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_host_receipt_rejects_empty_ambiguous_fanout(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-empty-host.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        request = StopRequest(
            scope=StopScope.HOST,
            actor_id="did:test:operator",
            correlation_id="empty-host-fanout",
        )

        with pytest.raises(ValueError, match="at least one target outcome"):
            await store.persist(request, (), door=StopDoor.AGENT)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_host_receipt_reader_rejects_legacy_empty_fanout(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.stop.receipt import _fingerprint, _identifier_digest

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-empty-host-read.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        request = StopRequest(
            scope=StopScope.HOST,
            actor_id="did:test:operator",
            correlation_id="legacy-empty-host-fanout",
        )
        await db.execute(
            "INSERT INTO stop_receipts ("
            "receipt_id, operation_id, request_fingerprint, scope, actor_id, "
            "requested_target, target_agent_id, reason, cascade, occurred_at, "
            "turn_id, span_id, trace_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "legacy-empty-receipt",
                _identifier_digest("operation", request.correlation_id),
                _fingerprint(request),
                StopScope.HOST.value,
                request.actor_id,
                None,
                None,
                None,
                1,
                "2026-08-28T00:00:00+00:00",
                None,
                None,
                None,
            ),
        )

        with pytest.raises(StopReceiptCorruptError, match="missing its target"):
            await store.load(request)
    finally:
        await db.close()


class _FailingStore:
    def __init__(self, *, fail_load=False, fail_persist=False):
        self.fail_load = fail_load
        self.fail_persist = fail_persist

    async def load(self, _request):
        if self.fail_load:
            raise RuntimeError("store unavailable")
        return None

    async def persist(self, _request, _outcomes, **_kwargs):
        if self.fail_persist:
            raise RuntimeError("write unavailable")
        raise AssertionError("test store expected to fail")


@pytest.mark.asyncio
async def test_unreadable_receipt_store_prevents_cancellation():
    cancel = AsyncMock(return_value=StopDisposition.STOPPED)
    request = _request()
    authority = CancellationAuthority(
        lambda: (
            CooperativeStopTarget(
                "agent-runtime-7",
                "did:test:agent",
                cancel,
                turn_ids=frozenset({request.target}),
            ),
        ),
        cleanup_registry=StopCleanupRegistry(),
        receipt_store=_FailingStore(fail_load=True),
        door=StopDoor.AGENT,
    )

    outcomes = await authority.stop(request)

    cancel.assert_not_awaited()
    assert outcomes[0].disposition is StopDisposition.REFUSED
    assert "not attempted" in (outcomes[0].detail or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal_disposition",
    [StopDisposition.STOPPED, StopDisposition.ALREADY_COMPLETE],
)
async def test_failed_receipt_write_never_reports_unwitnessed_stop(
    terminal_disposition,
):
    calls = 0

    async def cancel(_request):
        nonlocal calls
        calls += 1
        return terminal_disposition

    request = _request()
    authority = CancellationAuthority(
        lambda: (
            CooperativeStopTarget(
                "agent-runtime-7",
                "did:test:agent",
                cancel,
                turn_ids=frozenset({request.target}),
            ),
        ),
        cleanup_registry=StopCleanupRegistry(),
        receipt_store=_FailingStore(fail_persist=True),
        door=StopDoor.AGENT,
    )

    outcomes = await authority.stop(request)

    assert calls == 1
    assert outcomes[0].disposition is StopDisposition.REFUSED
    assert outcomes[0].receipt_id is None
    assert "may have completed" in (outcomes[0].detail or "")


@pytest.mark.asyncio
async def test_claim_heartbeat_uses_quarter_lease_cadence_and_joins_on_exit(
    monkeypatch,
):
    """The heartbeat schedule and owner join do not depend on wall time."""

    lease_seconds = 4.0
    interval = lease_seconds / 4
    store = StopReceiptStore(object(), claim_lease_seconds=lease_seconds)
    claim = StopOperationClaim(
        operation_id="heartbeat-cadence",
        request_fingerprint="fingerprint",
        claim_id="claim-heartbeat-cadence",
    )
    claim_held = asyncio.Event()
    body_release = asyncio.Event()
    body_left = asyncio.Event()
    renewal_entered = [asyncio.Event() for _ in range(3)]
    renewal_release = [asyncio.Event() for _ in range(3)]
    renewal_finished = [asyncio.Event() for _ in range(3)]
    renewal_times = []
    timer_armed = [asyncio.Event() for _ in range(3)]
    timer_observations = []
    renewal_owner = None

    loop = asyncio.get_running_loop()
    call_at = loop.call_at

    def observe_renewal_timer(when, callback, *args, context=None):
        nonlocal renewal_owner
        handle = call_at(when, callback, *args, context=context)
        current = asyncio.current_task()
        if (
            current is not None
            and current.get_name() == "stop-operation-claim-lease"
            and (renewal_owner is None or current is renewal_owner)
        ):
            renewal_owner = current
            if len(timer_observations) < len(timer_armed):
                index = len(timer_observations)
                timer_observations.append((when, handle))
                timer_armed[index].set()
        return handle

    monkeypatch.setattr(loop, "call_at", observe_renewal_timer)

    async def controlled_renew(actual_claim):
        assert actual_claim is claim
        index = len(renewal_times)
        renewal_times.append(asyncio.get_running_loop().time())
        renewal_entered[index].set()
        await renewal_release[index].wait()
        renewal_finished[index].set()
        return True

    monkeypatch.setattr(store, "renew_claim", controlled_renew)

    async def hold() -> None:
        async with store.hold_claim(claim):
            try:
                claim_held.set()
                await body_release.wait()
            finally:
                body_left.set()

    task = asyncio.create_task(hold())
    settled = None
    with pinned_loop_clock() as clock:
        started = clock.time()
        try:
            await await_within_hang_guard(
                claim_held.wait(), step="the Stop claim being held"
            )
            await await_within_hang_guard(
                timer_armed[0].wait(), step="Stop claim renewal timer 1 arming"
            )
            for index in range(2):
                clock.advance(interval)
                await await_within_hang_guard(
                    renewal_entered[index].wait(),
                    step=f"Stop claim renewal {index + 1} starting",
                )
                renewal_release[index].set()
                await await_within_hang_guard(
                    renewal_finished[index].wait(),
                    step=f"Stop claim renewal {index + 1} finishing",
                )
                await await_within_hang_guard(
                    timer_armed[index + 1].wait(),
                    step=f"Stop claim renewal timer {index + 2} arming",
                )

            clock.advance(interval)
            await await_within_hang_guard(
                renewal_entered[2].wait(),
                step="Stop claim renewal 3 starting",
            )
            body_release.set()
            await await_within_hang_guard(
                body_left.wait(), step="the claim body leaving"
            )
            await asyncio.sleep(0)
            assert task.done() is False

            renewal_release[2].set()
            settled = await await_within_hang_guard(
                asyncio.gather(task, return_exceptions=True),
                step="the claim heartbeat owner joining",
            )
        finally:
            body_release.set()
            for release in renewal_release:
                release.set()
            if settled is None:
                settled = await await_within_hang_guard(
                    asyncio.gather(task, return_exceptions=True),
                    step="the claim heartbeat fixture settling",
                )

    assert settled == [None]
    assert [renewed - started for renewed in renewal_times] == pytest.approx(
        [interval, 2 * interval, 3 * interval]
    )
    assert renewal_owner is not None
    assert renewal_owner.get_name() == "stop-operation-claim-lease"
    assert [when - started for when, _handle in timer_observations] == pytest.approx(
        [interval, 2 * interval, 3 * interval]
    )
    assert all(handle.when() == when for when, handle in timer_observations)
    assert len({id(handle) for _when, handle in timer_observations}) == 3
    assert all(event.is_set() for event in renewal_finished)


@pytest.mark.asyncio
async def test_operation_claim_precedes_concurrent_target_side_effect(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-claim-race.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        request = _request(correlation_id="one-effect")
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def cancel(_request):
            nonlocal calls
            calls += 1
            started.set()
            if calls == 1:
                await release.wait()
            return StopDisposition.STOPPED

        def authority():
            return CancellationAuthority(
                lambda: (
                    CooperativeStopTarget(
                        "agent-runtime-7",
                        "did:test:agent",
                        cancel,
                        turn_ids=frozenset({request.target}),
                    ),
                ),
                cleanup_registry=StopCleanupRegistry(),
                receipt_store=store,
                door=StopDoor.AGENT,
            )

        first = asyncio.create_task(authority().stop(request))
        await started.wait()
        overlapping = await authority().stop(request)
        release.set()
        committed = await first
        assert overlapping[0].disposition is StopDisposition.REFUSED
        assert "already in progress" in (overlapping[0].detail or "")
        assert calls == 1

        replay = await authority().stop(request)
        assert committed == replay
        assert calls == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_cancelled_caller_cannot_split_effect_from_receipt(tmp_path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-owned-receipt.db"))
    try:
        store = StopReceiptStore(db)
        await store.ensure_schema()
        request = _request(correlation_id="caller-cancelled-stop")
        started = asyncio.Event()
        release = asyncio.Event()

        async def cancel(_request):
            started.set()
            await release.wait()
            return StopDisposition.STOPPED

        authority = CancellationAuthority(
            lambda: (
                CooperativeStopTarget(
                    "agent-runtime-7",
                    "did:test:agent",
                    cancel,
                    turn_ids=frozenset({request.target}),
                ),
            ),
            cleanup_registry=StopCleanupRegistry(),
            receipt_store=store,
            door=StopDoor.AGENT,
        )
        operation = asyncio.create_task(authority.stop(request))
        await started.wait()
        operation.cancel()
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await operation
        receipt = await store.load(request)
        assert receipt is not None
        assert receipt.outcomes[0].disposition is StopDisposition.STOPPED
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_cancelled_caller_cannot_split_claim_from_effect(tmp_path):
    """Cancellation after claim commit cannot strand an in-progress operation."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "stop-owned-claim.db"))
    try:
        durable_store = StopReceiptStore(db)
        await durable_store.ensure_schema()
        claim_committed = asyncio.Event()
        release_claim = asyncio.Event()

        class DelayedClaimStore:
            load = durable_store.load
            persist = durable_store.persist
            hold_claim = durable_store.hold_claim

            async def claim(self, request):
                claim = await durable_store.claim(request)
                claim_committed.set()
                await release_claim.wait()
                return claim

        request = _request(correlation_id="caller-cancelled-after-claim")
        calls = 0

        async def cancel(_request):
            nonlocal calls
            calls += 1
            return StopDisposition.STOPPED

        def authority():
            return CancellationAuthority(
                lambda: (
                    CooperativeStopTarget(
                        "agent-runtime-7",
                        "did:test:agent",
                        cancel,
                        turn_ids=frozenset({request.target}),
                    ),
                ),
                cleanup_registry=StopCleanupRegistry(),
                receipt_store=DelayedClaimStore(),
                door=StopDoor.AGENT,
            )

        operation = asyncio.create_task(authority().stop(request))
        await claim_committed.wait()
        operation.cancel()
        release_claim.set()

        with pytest.raises(asyncio.CancelledError):
            await operation

        receipt = await durable_store.load(request)
        assert receipt is not None
        assert receipt.outcomes[0].disposition is StopDisposition.STOPPED
        assert (await authority().stop(request)) == receipt.outcomes
        assert calls == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_acknowledged_stop_preserves_whitespace_only_request_id(tmp_path):
    """Receipt admission lookup follows the opaque invocation-ID contract."""

    from kestrel_sovereign.storage.async_database import AsyncDatabase

    db = await AsyncDatabase.sqlite(str(tmp_path / "opaque-stop-target.db"))
    store = StopReceiptStore(db)
    await store.ensure_schema()
    request = StopRequest(
        scope=StopScope.TURN,
        actor_id="did:test:operator",
        target=" ",
        target_agent_id="did:test:opaque-agent",
        correlation_id="opaque-stop-operation",
    )
    try:
        await store.persist(request, _outcomes(request), door=StopDoor.AGENT)
        assert await store.has_acknowledged_turn_stop(
            "did:test:opaque-agent", " "
        )
    finally:
        await db.close()


def test_live_endpoint_without_receipt_store_refuses_before_cancellation():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router

    app = FastAPI()
    app.include_router(router)
    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    agent._active_request_ids = {"turn-7"}
    agent.cancel_current_request = MagicMock(return_value=True)
    app.state.agent = agent

    response = TestClient(app).post(
        "/api/agent/stop",
        json={"request_id": "turn-7"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Cooperative Stop could not be confirmed."
    agent.cancel_current_request.assert_not_called()


@pytest.mark.parametrize(
    ("body", "target_is_turn_id"),
    [
        ({"turn_id": "turn-public"}, True),
        ({"request_id": "request-private"}, False),
    ],
)
def test_live_turn_receipt_uses_lifecycle_address_and_target_span(
    body,
    target_is_turn_id,
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router

    store = _EndpointReplayStore()
    app = FastAPI()
    app.include_router(router)
    app.state.stop_receipt_store = store
    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    agent._active_request_ids = {"request-private"}
    agent._current_request_id = "request-private"
    agent.active_turn_request_bindings = MagicMock(
        return_value={"turn-public": ("request-private", 7)}
    )
    agent.active_turn_trace_identities = MagicMock(
        return_value={
            "turn-public": (
                "0123456789abcdef0123456789abcdef",
                "0123456789abcdef",
            )
        }
    )
    agent.cancel_current_request = MagicMock(return_value=True)
    agent.wait_for_request_completion = AsyncMock(return_value=None)
    app.state.agent = agent
    # Caller-supplied display/correlation claims are deliberately ignored.
    body = {**body, "trace_id": "forged", "span_id": "forged"}

    response = TestClient(app).post("/api/agent/stop", json=body)

    assert response.status_code == 200, response.text
    assert response.json()["turn_id"] == "turn-public"
    assert store.request.turn_id == "turn-public"
    assert store.request.trace_id == "0123456789abcdef0123456789abcdef"
    assert store.request.span_id == "0123456789abcdef"
    assert store.request.target_is_turn_id is target_is_turn_id
    expected_cancel = {"request_id": "request-private"}
    if target_is_turn_id:
        expected_cancel["generation"] = 7
    agent.cancel_current_request.assert_called_once_with(**expected_cancel)


def test_missing_turn_trace_evidence_does_not_weaken_stop_or_receipt():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router

    store = _EndpointReplayStore()
    app = FastAPI()
    app.include_router(router)
    app.state.stop_receipt_store = store
    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    agent._active_request_ids = {"request-private"}
    agent.active_turn_request_bindings = MagicMock(
        return_value={"turn-public": ("request-private", 1)}
    )
    agent.active_turn_trace_identities = MagicMock(return_value={})
    agent.cancel_current_request = MagicMock(return_value=True)
    agent.wait_for_request_completion = AsyncMock(return_value=None)
    app.state.agent = agent

    response = TestClient(app).post(
        "/api/agent/stop",
        json={"turn_id": "turn-public"},
    )

    assert response.status_code == 200, response.text
    assert store.request.turn_id == "turn-public"
    assert store.request.trace_id is None
    assert store.request.span_id is None
    assert response.json()["stop_outcomes"][0]["receipt_id"]


def test_malformed_internal_turn_trace_inventory_fails_closed():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router

    app = FastAPI()
    app.include_router(router)
    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    agent._active_request_ids = {"request-private"}
    agent.active_turn_request_bindings = MagicMock(
        return_value={"turn-public": ("request-private", 1)}
    )
    agent.active_turn_trace_identities = MagicMock(
        return_value={"turn-public": ("not-w3c", "not-w3c")}
    )
    app.state.agent = agent

    response = TestClient(app).post(
        "/api/agent/stop",
        json={"turn_id": "turn-public"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Error stopping agent."
    agent.cancel_current_request.assert_not_called()


def test_live_endpoint_waits_for_remote_owner_before_reporting_stopped():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router

    app = FastAPI()
    app.include_router(router)
    app.state.stop_receipt_store = _EndpointReplayStore()
    remote = MagicMock()
    remote.request_turn = AsyncMock(
        return_value=DistributedStopTicket(("remote-generation",))
    )
    remote.wait_for_stop = AsyncMock(return_value=StopDisposition.STOPPED)
    app.state.distributed_invocation_registry = remote
    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    agent._active_request_ids = set()
    agent.cancel_current_request = MagicMock(return_value=False)
    app.state.agent = agent

    response = TestClient(app).post(
        "/api/agent/stop",
        json={"request_id": "turn-on-replica-a"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["cancelled"] is True
    remote.request_turn.assert_awaited_once_with(
        "did:test:agent", "turn-on-replica-a"
    )
    remote.wait_for_stop.assert_awaited_once()


def test_public_turn_stop_queries_shared_binding_without_local_inventory():
    """Replica B must resolve a turn running only on replica A durably."""

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router

    app = FastAPI()
    app.include_router(router)
    app.state.stop_receipt_store = _EndpointReplayStore()
    remote = MagicMock()
    remote.request_public_turn = AsyncMock(
        return_value=DistributedStopTicket(("remote-generation",))
    )
    remote.wait_for_stop = AsyncMock(return_value=StopDisposition.STOPPED)
    app.state.distributed_invocation_registry = remote
    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    # A same-spelled private request on replica B must not capture the typed
    # public address whose durable UUID belongs to replica A.
    agent._active_request_ids = {"turn-on-replica-a"}
    agent.active_turn_request_bindings = MagicMock(return_value={})
    agent.cancel_current_request = MagicMock(return_value=False)
    app.state.agent = agent

    response = TestClient(app).post(
        "/api/agent/stop",
        json={"turn_id": "turn-on-replica-a"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["cancelled"] is True
    remote.request_public_turn.assert_awaited_once_with(
        "did:test:agent", "turn-on-replica-a"
    )
    remote.wait_for_stop.assert_awaited_once()
    agent.cancel_current_request.assert_not_called()


def test_public_turn_distributed_stop_preserves_captured_generation():
    """A public turn snapshot must not widen into every reused request ID."""

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router

    app = FastAPI()
    app.include_router(router)
    app.state.stop_receipt_store = _EndpointReplayStore()
    remote = MagicMock()
    remote.request_public_turn = AsyncMock(
        return_value=DistributedStopTicket(("remote-generation",))
    )
    remote.wait_for_stop = AsyncMock(return_value=StopDisposition.STOPPED)
    app.state.distributed_invocation_registry = remote
    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    agent._active_request_ids = {"private-request"}
    agent.active_turn_request_bindings = MagicMock(
        return_value={"public-turn": ("private-request", 7)}
    )
    agent.cancel_current_request = MagicMock(return_value=False)
    app.state.agent = agent

    response = TestClient(app).post(
        "/api/agent/stop",
        json={"turn_id": "public-turn"},
    )

    assert response.status_code == 200, response.text
    remote.request_public_turn.assert_awaited_once_with(
        "did:test:agent",
        "public-turn",
    )


def test_distributed_agent_stop_excludes_post_snapshot_local_turn():
    """Local cancellation must use the same durable snapshot as peer replicas."""

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router

    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    agent._active_request_ids = {"snapshot-turn"}
    agent.cancel_current_request = MagicMock(return_value=True)
    agent.wait_for_request_completion = AsyncMock(
        return_value=RequestCompletionDisposition.COMPLETED
    )

    class SnapshotRegistry:
        async def request_agent(self, agent_id):
            assert agent_id == agent.agent_id
            # This turn begins after the durable agent-wide snapshot. It must
            # survive here just as it would on any other replica.
            agent._active_request_ids.add("post-snapshot-turn")
            return DistributedStopTicket(("snapshot-generation",))

        def cancel_local_ticket(self, ticket):
            assert ticket.generation_ids == ("snapshot-generation",)
            assert agent.cancel_current_request(
                request_id="snapshot-turn",
                generation=7,
            )
            return (("snapshot-turn", 7),)

        async def wait_for_stop(self, ticket):
            assert ticket.generation_ids == ("snapshot-generation",)
            return StopDisposition.STOPPED

    app = FastAPI()
    app.include_router(router)
    app.state.stop_receipt_store = _EndpointReplayStore()
    app.state.distributed_invocation_registry = SnapshotRegistry()
    app.state.agent = agent

    response = TestClient(app).post("/api/agent/stop", json={})

    assert response.status_code == 200, response.text
    assert response.json()["cancelled"] is True
    agent.cancel_current_request.assert_called_once_with(
        request_id="snapshot-turn",
        generation=7,
    )
    agent.wait_for_request_completion.assert_awaited_once_with(
        "snapshot-turn",
        generation=7,
    )


@pytest.mark.parametrize(
    "correlation_id", ["", "   ", 7, "\ud800", "x" * 257]
)
def test_live_endpoint_rejects_invalid_stop_correlation_identity(correlation_id):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router

    app = FastAPI()
    app.include_router(router)

    # Encode explicitly with JSON escapes so a lone surrogate reaches the
    # application parser. httpx's convenience ``json=`` path encodes with
    # ensure_ascii=False and rejects it in the client before the endpoint runs.
    response = TestClient(app).post(
        "/api/agent/stop",
        content=json.dumps(
            {"correlation_id": correlation_id}, ensure_ascii=True
        ).encode("ascii"),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Stop correlation_id must be a non-empty valid Unicode string."
    )


@pytest.mark.parametrize("request_id", ["", 0, False, None])
def test_live_endpoint_rejects_falsey_explicit_request_id(request_id):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router

    app = FastAPI()
    app.include_router(router)
    app.state.stop_receipt_store = _EndpointReplayStore()
    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    agent._active_request_ids = {"turn-a", "turn-b"}
    agent.cancel_current_request = MagicMock(return_value=True)
    app.state.agent = agent

    response = TestClient(app).post(
        "/api/agent/stop",
        json={"request_id": request_id},
    )

    assert response.status_code == 400
    agent.cancel_current_request.assert_not_called()


def test_live_endpoint_stops_opaque_whitespace_request_id():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router

    app = FastAPI()
    app.include_router(router)
    app.state.stop_receipt_store = _EndpointReplayStore()
    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    agent._active_request_ids = {" "}
    agent.cancel_current_request = MagicMock(return_value=True)
    agent.wait_for_request_completion = AsyncMock(return_value=None)
    app.state.agent = agent

    response = TestClient(app).post(
        "/api/agent/stop",
        json={"request_id": " "},
    )

    assert response.status_code == 200, response.text
    agent.cancel_current_request.assert_called_once_with(request_id=" ")


def test_live_endpoint_replays_client_stop_correlation_without_recancelling():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from kestrel_sovereign.endpoints.agent import router
    app = FastAPI()
    app.include_router(router)
    app.state.stop_receipt_store = _EndpointReplayStore()
    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    agent._active_request_ids = {"turn-7"}
    agent.cancel_current_request = MagicMock(return_value=True)
    agent.wait_for_request_completion = AsyncMock(return_value=None)
    app.state.agent = agent
    client = TestClient(app)
    body = {"request_id": "turn-7", "correlation_id": "stop-operation-7"}

    first = client.post("/api/agent/stop", json=body)
    retry = client.post("/api/agent/stop", json=body)

    assert first.status_code == 200
    assert retry.status_code == 200
    assert first.json()["stop_outcomes"] == retry.json()["stop_outcomes"]
    assert first.json()["stop_outcomes"][0]["receipt_id"]
    agent.cancel_current_request.assert_called_once_with(request_id="turn-7")


def test_live_endpoint_bounds_durable_admissions_per_authenticated_caller():
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient
    from slowapi import _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded

    from kestrel_sovereign.auth import CallerContext
    from kestrel_sovereign.endpoints.agent import router
    from kestrel_sovereign.rate_limit import limiter

    class _StatelessReceiptStore:
        async def load(self, _request):
            return None

        async def persist(self, request, outcomes, **_kwargs):
            receipt_id = f"receipt-{request.correlation_id}"
            return StopReceipt(
                receipt_id=receipt_id,
                operation_id=request.correlation_id,
                request_fingerprint="test-fingerprint",
                scope=request.scope.value,
                actor_id=request.actor_id,
                requested_target=request.target,
                target_agent_id=request.target_agent_id,
                reason=request.reason,
                cascade=request.cascade,
                occurred_at="2026-08-30T00:00:00+00:00",
                turn_id=request.turn_id,
                span_id=request.span_id,
                trace_id=request.trace_id,
                outcomes=tuple(
                    replace(outcome, receipt_id=receipt_id)
                    for outcome in outcomes
                ),
            )

    app = FastAPI()
    app.state.limiter = limiter
    app.add_exception_handler(
        RateLimitExceeded,
        _rate_limit_exceeded_handler,
    )
    app.include_router(router)
    app.state.stop_receipt_store = _StatelessReceiptStore()
    agent = MagicMock()
    agent.agent_id = "did:test:agent"
    agent._active_request_ids = set()
    agent.cancel_current_request = MagicMock(return_value=False)
    app.state.agent = agent

    @app.middleware("http")
    async def bind_caller(request: Request, call_next):
        request.state.caller = CallerContext.authenticated(
            request.headers["X-Test-Caller"]
        )
        return await call_next(request)

    client = TestClient(app)
    first_caller = f"caller-a-{uuid4()}"
    statuses = [
        client.post(
            "/api/agent/stop",
            headers={"X-Test-Caller": first_caller},
            json={
                "request_id": f"missing-request-{index}",
                "correlation_id": f"bounded-stop-{index}-{uuid4()}",
            },
        ).status_code
        for index in range(121)
    ]

    assert statuses[:120] == [200] * 120
    assert statuses[120] == 429
    assert client.post(
        "/api/agent/stop",
        headers={"X-Test-Caller": f"caller-b-{uuid4()}"},
        json={
            "request_id": "other-callers-request",
            "correlation_id": f"other-callers-stop-{uuid4()}",
        },
    ).status_code == 200
