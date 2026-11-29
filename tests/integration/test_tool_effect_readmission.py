"""Claim-free readmission of a re-claimed A2A cognition delivery's key (#4091).

Native SQLite and PostgreSQL journals, a real durable delivery ledger in the
same database and genuinely re-claimed leases. ``admit`` stays single use; these
cases pin the one exception and every condition that refuses it.
"""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import replace

from cryptography.fernet import Fernet
import pytest
import pytest_asyncio
from kestrel_sdk.signals import Signal, SignalMode

from kestrel_sovereign.a2a.scope import NativeRecipientScope
from kestrel_sovereign.signals import DurableConsumerRegistration
from kestrel_sovereign.signals.durable import DurableSignalStore
from kestrel_sovereign.signals.sources import a2a_cognition_consumers, channels
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.tool_effect_store import (
    ClaimFreeReadmission, ToolEffectAttemptClosed, ToolEffectAttemptSuperseded,
    ToolEffectOperationConflict, ToolEffectReadmissionRefused,
    ToolEffectReconciliationRequired, ToolEffectStore, claim_free_readmission,
    readmittable_cognition_consumers,
)


pytestmark = pytest.mark.asyncio

AGENT = "did:test:readmission-recipient"
OWNER = "dispatcher:readmission-test"
NAMESPACE = ["signal", "a2a.task_submitted"]
KEY = "fenced-a2a-input"
REQUEST = {"route": "a2a.task_submitted", "input_digest": "original-input"}


@pytest_asyncio.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.native_postgres)])
async def ledger(tmp_path, monkeypatch, request):
    """One database holding the journal and the durable delivery ledger."""
    monkeypatch.setenv("KESTREL_DATA_KEY", Fernet.generate_key().decode())

    async def no_core_schema(db):
        pass

    async with AsyncExitStack() as cleanup:
        if request.param == "postgres":
            from tests.utils.postgres_schema import (
                disposable_postgres_schema, postgres_test_url, with_search_path,
            )
            dsn = postgres_test_url()
            if not dsn:
                pytest.skip("PostgreSQL test URL is not configured")
            admin = await AsyncDatabase.postgres(dsn, min_pool_size=1, max_pool_size=2,
                schema_initializer=no_core_schema)
            cleanup.push_async_callback(admin.close)
            schema = await cleanup.enter_async_context(disposable_postgres_schema(admin, "tool_effect_readmit"))

            async def reopen():
                return await AsyncDatabase.postgres(with_search_path(dsn, schema),
                    min_pool_size=1, max_pool_size=3, schema_initializer=no_core_schema)
        else:
            async def reopen():
                return await AsyncDatabase.sqlite(str(tmp_path / "journal.db"),
                    schema_initializer=no_core_schema)

        async def journal_on(db, **options):
            store = ToolEffectStore(db, scope=NativeRecipientScope(AGENT), **options)
            await store.initialize()
            cleanup.push_async_callback(store.close)
            return store

        db = await reopen()
        cleanup.push_async_callback(db.close)
        deliveries = DurableSignalStore(db.backend)
        await deliveries.initialize()
        await deliveries.register_runtime_owner(agent_id=AGENT, owner_id=OWNER)
        store = await journal_on(db)
        yield store, deliveries, reopen, journal_on, cleanup


SUBMITTED_CONSUMER = next(c for c, s in a2a_cognition_consumers() if s == "a2a.task_submitted")
COMPLETE_CONSUMER = next(c for c, s in a2a_cognition_consumers() if s == "a2a.task_complete")


async def reclaimed_lease(deliveries, *, claims=2, consumer_id=SUBMITTED_CONSUMER,
                          source="a2a.task_submitted"):
    """Persist one wake, then claim it ``claims`` times, releasing between."""
    await deliveries.register_consumer(DurableConsumerRegistration(
        consumer_id=consumer_id, source=source, agent_id=AGENT, max_attempts=0))
    signal = Signal(source=source, kind="inbound", mode=SignalMode.COGNITION,
        payload={"task_id": "native-task", "input_revision": 0}, target_agent=AGENT)
    persisted = await deliveries.persist_signal(signal, agent_id=AGENT,
        source_event_id=f"{consumer_id}:native-task:0", retention_days=1)
    delivery = await deliveries.claim_delivery_for_event(agent_id=AGENT,
        consumer_id=consumer_id, event_id=persisted.event_id, executor_id=OWNER)
    assert delivery is not None and delivery.attempts == 1
    for _ in range(claims - 1):
        delivery = await reclaim(deliveries, delivery)
    return delivery


async def reclaim(deliveries, delivery):
    """Release one fenced lease for retry, then claim it again as its owner."""
    released = await deliveries.nack_delivery(agent_id=AGENT, consumer_id=delivery.consumer_id,
        delivery_id=delivery.delivery_id, lease_token=delivery.lease_token,
        error="fenced attempt released its lease")
    assert released.status == "retry"
    claimed = await deliveries.claim_delivery_for_event(agent_id=AGENT,
        consumer_id=delivery.consumer_id, event_id=delivery.event_id, executor_id=OWNER)
    assert claimed is not None and claimed.attempts == delivery.attempts + 1
    return claimed


def authority(delivery, key=KEY):
    return claim_free_readmission(delivery, client_key=key)


async def admit(store, *, key=KEY, request=REQUEST):
    return await store.admit(namespace=NAMESPACE, client_key=key, request=request)


async def readmit(store, granted, *, key=KEY, request=REQUEST):
    return await store.readmit_claim_free(namespace=NAMESPACE, client_key=key,
        request=request, authority=granted)


async def operation_row(store):
    return await store.database.fetchone(
        "SELECT attempt_id, state, latched FROM tool_effect_operations")


async def test_inventory_is_exactly_the_three_a2a_cognition_consumers():
    assert readmittable_cognition_consumers() == {
        "core.a2a.question_answered.cognition",
        "core.a2a-task-complete-cognition-v1",
        "core.a2a-task-submitted-cognition-v1",
    }


@pytest.mark.parametrize("not_executed", [0, 2], ids=["claim-free", "not-executed-only"])
async def test_open_claim_free_key_is_handed_to_a_new_attempt(ledger, not_executed):
    """T1/T2 store half: the fenced attempt is superseded, never replayed."""
    store, deliveries, *_ = ledger
    fenced = await admit(store)
    for name in range(not_executed):
        claim = await store.claim(fenced, registration=f"refused-before-dispatch-{name}", arguments={})
        await store.settle(claim, state="NOT_EXECUTED")
    with pytest.raises(ToolEffectReconciliationRequired):
        await admit(store)
    lease = await reclaimed_lease(deliveries)
    current = await readmit(store, authority(lease))
    assert current.operation_digest == fenced.operation_digest
    assert await operation_row(store) == (current.attempt_id, "OPEN", 0)
    with pytest.raises(ToolEffectAttemptSuperseded):
        await store.claim(fenced, registration="late-fenced-effect", arguments={})
    with pytest.raises(ToolEffectAttemptSuperseded):
        await store.finish(fenced)
    claim = await store.claim(current, registration="readmitted-effect", arguments={})
    await store.settle(claim, state="RETURNED_OK")
    await store.finish(current)
    assert await operation_row(store) == (current.attempt_id, "CLOSED", 0)
    # A CLOSED attempt is never superseded, so the journal stops tracking it.
    assert store._admitted_here == {}
    # The new attempt's effect makes the key single use again.
    with pytest.raises(ToolEffectReadmissionRefused):
        await readmit(store, authority(await reclaim(deliveries, lease)))


@pytest.mark.parametrize("terminal", ["RETURNED_OK", "RETURNED_ERROR", "UNCONFIRMED", "STARTED"])
async def test_any_effect_capable_claim_refuses_readmission(ledger, terminal):
    """T3 store half: a claim that may have executed keeps reconcile-first."""
    store, deliveries, *_ = ledger
    fenced = await admit(store)
    claim = await store.claim(fenced, registration="owned-effect", arguments={})
    if terminal != "STARTED":
        await store.settle(claim, state=terminal)
    before = await operation_row(store)
    with pytest.raises(ToolEffectReadmissionRefused) as refused:
        await readmit(store, authority(await reclaimed_lease(deliveries)))
    assert refused.value.reason == ("latched" if terminal == "UNCONFIRMED" else "effects")
    counts = refused.value.counts
    assert counts["unsettled" if terminal == "STARTED" else terminal.lower()] == 1
    assert await operation_row(store) == before
    if terminal == "STARTED":
        # The original attempt still owns its unsettled claim.
        await store.settle(claim, state="RETURNED_OK")


@pytest.mark.parametrize("not_executed", [False, True], ids=["claim-free", "not-executed"])
async def test_closed_operation_is_refused_even_when_claim_free(ledger, not_executed):
    """C1: CLOSED may have reached its caller; only OPEN is re-admitted."""
    store, deliveries, *_ = ledger
    fenced = await admit(store)
    if not_executed:
        claim = await store.claim(fenced, registration="refused-before-dispatch", arguments={})
        await store.settle(claim, state="NOT_EXECUTED")
    await store.finish(fenced)
    before = await operation_row(store)
    with pytest.raises(ToolEffectReadmissionRefused) as refused:
        await readmit(store, authority(await reclaimed_lease(deliveries)))
    assert refused.value.reason == "closed"
    assert await operation_row(store) == before
    with pytest.raises(ToolEffectAttemptClosed):
        await store.claim(fenced, registration="closed-effect", arguments={})


def pause_inside_old_finish(store, fenced, locked, release):
    """Pause the old attempt's fixed terminal writer after its CLOSED UPDATE.

    The writer is native and commits in one call, so it is paused at the read
    it makes between that UPDATE and its COMMIT: the row stays locked (on
    PostgreSQL) or the writer slot stays held (on SQLite). Returns an undo.
    """
    backend = store.backend
    if backend.backend_type == "sqlite":
        name = "_verify_original_signal_outcome"
        original = getattr(backend, name)

        async def paused(conn, journal):
            if journal is fenced._terminal and not locked.is_set():
                locked.set()
                await release.wait()
            return await original(conn, journal)
    else:
        name = "_read_original_signal_outcome_relation"
        original = getattr(backend, name)
        reads = []

        async def paused(connection, relation, *, journal=None, role="primary"):
            if journal is fenced._terminal and role == "primary":
                reads.append(relation)
                # The first read precedes the UPDATE; the second follows it.
                if len(reads) == 2 and not locked.is_set():
                    locked.set()
                    await release.wait()
            return await original(connection, relation, journal=journal, role=role)

    setattr(backend, name, paused)
    return lambda: delattr(backend, name)


@pytest.mark.parametrize("old", ["claim", "finish"])
@pytest.mark.parametrize("winner", ["readmission", "old-attempt"])
async def test_concurrent_old_attempt_write_and_readmission_serialize(ledger, winner, old):
    """T4/C2/C1: the old attempt's claim or CLOSED write races the readmission.

    One journal, as in production: on PostgreSQL each side runs on its own
    pooled connection; on SQLite they share its single writer. The winner
    pauses inside its transaction right after taking the operation row lock.
    The loser starts only once that lock is held, so it must wait on it (on
    PostgreSQL observed in pg_stat_activity) instead of running before or
    after it. Then the winner commits.

    ``finish`` is the old attempt's CLOSED write. If it wins the readmission
    refuses the CLOSED operation; if the readmission wins it is superseded.
    """
    store, deliveries, *_ = ledger
    fenced = await admit(store)
    granted = authority(await reclaimed_lease(deliveries))
    locked, release = asyncio.Event(), asyncio.Event()
    original_execute = store.database.execute
    tasks = {}

    async def pause_after_row_lock(query, *args, **kwargs):
        result = await original_execute(query, *args, **kwargs)
        if (asyncio.current_task() is tasks.get("winner") and not locked.is_set()
                and "SET revision = revision + 1" in query):
            locked.set()
            await release.wait()
        return result

    async def old_attempt():
        if old == "finish":
            return await store.finish(fenced)
        return await store.claim(fenced, registration="racing-old-effect", arguments={})

    async def after_winner_locks(operation):
        await locked.wait()
        return await operation()

    store.database.execute = pause_after_row_lock
    undo = (pause_inside_old_finish(store, fenced, locked, release)
            if old == "finish" and winner == "old-attempt" else None)
    try:
        if winner == "old-attempt":
            tasks["winner"] = asyncio.create_task(old_attempt())
            tasks["loser"] = asyncio.create_task(after_winner_locks(lambda: readmit(store, granted)))
        else:
            tasks["winner"] = asyncio.create_task(readmit(store, granted))
            tasks["loser"] = asyncio.create_task(after_winner_locks(old_attempt))
        await asyncio.wait_for(locked.wait(), 10)
        if store.is_postgres:
            for _ in range(500):
                if await admin_lock_waiters(deliveries):
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail("the losing transaction never waited on the operation row lock")
        else:
            await asyncio.sleep(0.3)
        assert not tasks["loser"].done(), "the loser ran sequentially instead of contending"
        release.set()
        results = await asyncio.gather(tasks["winner"], tasks["loser"], return_exceptions=True)
    finally:
        release.set()
        store.database.execute = original_execute
        if undo is not None:
            undo()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
    old_result, readmitted = results if winner == "old-attempt" else results[::-1]
    states = await store.database.fetchall("SELECT state FROM tool_effect_claims")
    if winner == "readmission":
        assert isinstance(old_result, ToolEffectAttemptSuperseded), results
        assert await operation_row(store) == (readmitted.attempt_id, "OPEN", 0)
        assert states == []
    elif old == "claim":
        assert not isinstance(old_result, BaseException), results
        assert isinstance(readmitted, ToolEffectReadmissionRefused) and readmitted.reason == "effects"
        assert await operation_row(store) == (fenced.attempt_id, "OPEN", 0)
        assert states == [("STARTED",)]
    else:
        assert old_result is None, results
        assert isinstance(readmitted, ToolEffectReadmissionRefused) and readmitted.reason == "closed"
        assert await operation_row(store) == (fenced.attempt_id, "CLOSED", 0)
        assert states == []


@pytest.mark.parametrize("closed", [False, True], ids=["open", "closed"])
async def test_attempt_of_another_process_is_never_superseded(ledger, closed):
    """A stale owner's route in another process may still hold its attempt.

    That process's host sleeps; this one recovers its lease as a stale owner's
    and claims the delivery again. Its journal never admitted the attempt and
    cannot see that route, so it refuses to supersede it.
    """
    from datetime import datetime, timedelta, timezone

    store, deliveries, reopen, journal_on, cleanup = ledger
    sleeping_db = await reopen()
    cleanup.push_async_callback(sleeping_db.close)
    sleeping = await journal_on(sleeping_db)
    sleeping_owner = "dispatcher:sleeping-host"
    await deliveries.register_runtime_owner(agent_id=AGENT, owner_id=sleeping_owner)
    await deliveries.register_consumer(DurableConsumerRegistration(
        consumer_id=SUBMITTED_CONSUMER, source="a2a.task_submitted", agent_id=AGENT, max_attempts=0))
    persisted = await deliveries.persist_signal(Signal(source="a2a.task_submitted", kind="inbound",
        mode=SignalMode.COGNITION, payload={"task_id": "native-task", "input_revision": 0},
        target_agent=AGENT), agent_id=AGENT, source_event_id="sleeping:native-task:0", retention_days=1)
    first = await deliveries.claim_delivery_for_event(agent_id=AGENT, consumer_id=SUBMITTED_CONSUMER,
        event_id=persisted.event_id, executor_id=sleeping_owner)
    live = await admit(sleeping)
    if closed:
        await sleeping.finish(live)
    before = await operation_row(store)
    assert await deliveries.recover_abandoned_leases(agent_id=AGENT, recovering_owner_id=OWNER,
        stale_before=datetime.now(timezone.utc) + timedelta(hours=1)) == 1
    lease = await deliveries.claim_delivery_for_event(agent_id=AGENT, consumer_id=SUBMITTED_CONSUMER,
        event_id=persisted.event_id, executor_id=OWNER)
    assert lease.attempts == first.attempts + 1 and lease.lease_owner == OWNER
    with pytest.raises(ToolEffectReadmissionRefused) as refused:
        await readmit(store, authority(lease))
    assert refused.value.reason == ("closed" if closed else "other_process")
    assert await operation_row(store) == before
    if not closed:
        # The sleeping process's attempt is still the live one.
        claim = await sleeping.claim(live, registration="woken-effect", arguments={})
        await sleeping.settle(claim, state="RETURNED_OK")


async def admin_lock_waiters(deliveries):
    """Sessions of this database currently waiting on an operation row lock."""
    import asyncpg

    connection = await asyncpg.connect(deliveries.backend._dsn)
    try:
        return await connection.fetchval(
            "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
            "AND wait_event_type = 'Lock' AND query LIKE '%tool_effect_operations%'")
    finally:
        await connection.close()


async def test_forged_or_unbacked_authority_never_readmits(ledger):
    """T5/C4: only a lease an A2A cognition consumer holds now grants it."""
    store, deliveries, *_ = ledger
    await admit(store)
    before = await operation_row(store)
    lease = await reclaimed_lease(deliveries)
    # Strings cannot construct it; the mint requires the claimed ledger row.
    with pytest.raises(TypeError):
        ClaimFreeReadmission(object(), agent_id=AGENT, consumer_id=lease.consumer_id,
            delivery_id=lease.delivery_id, delivery_attempt=2, client_key=KEY,
            lease_owner=OWNER, lease_token=lease.lease_token)
    with pytest.raises(TypeError):
        claim_free_readmission(vars(lease), client_key=KEY)
    # A forged consumer id or a channel consumer is no A2A cognition consumer.
    for consumer in ("core.a2a-task-submitted-cognition-v1-forged", channels.DURABLE_COGNITION_CONSUMER_ID):
        assert claim_free_readmission(replace(lease, consumer_id=consumer), client_key=KEY) is None
    # A first claim, or a row not currently leased, proves no fenced attempt.
    assert claim_free_readmission(replace(lease, attempts=1), client_key=KEY) is None
    assert claim_free_readmission(replace(lease, status="retry"), client_key=KEY) is None
    # An A2A-looking record the ledger does not hold is refused by the store.
    for forged in (replace(lease, lease_token="guessed-token"), replace(lease, attempts=3),
                   replace(lease, consumer_id=COMPLETE_CONSUMER)):
        with pytest.raises(ToolEffectReadmissionRefused) as refused:
            await readmit(store, authority(forged))
        assert refused.value.reason == "lease"
    # Even a genuinely re-claimed lease of a non-A2A consumer is foreign.
    channel = await reclaimed_lease(deliveries, consumer_id=channels.DURABLE_COGNITION_CONSUMER_ID,
        source=channels.SOURCE_NAME)
    from kestrel_sovereign.tool_effect_store import _READMISSION_SEAL
    with pytest.raises(ToolEffectReadmissionRefused) as refused:
        await readmit(store, ClaimFreeReadmission(_READMISSION_SEAL, agent_id=AGENT,
            consumer_id=channel.consumer_id, delivery_id=channel.delivery_id,
            delivery_attempt=channel.attempts, client_key=KEY,
            lease_owner=channel.lease_owner, lease_token=channel.lease_token))
    assert refused.value.reason == "foreign"
    # One delivery's authority is bound to its own key and is spent by use.
    with pytest.raises(ToolEffectReadmissionRefused) as refused:
        await readmit(store, authority(lease, key="another-input"), key=KEY)
    assert refused.value.reason == "foreign"
    granted = authority(lease)
    first = await readmit(store, granted)
    with pytest.raises(ToolEffectReadmissionRefused) as refused:
        await readmit(store, granted)
    assert refused.value.reason == "spent"
    assert await operation_row(store) == (first.attempt_id, "OPEN", 0)
    assert before[0] != first.attempt_id
    # A CLOSED key stays refused under the same forged authorities.
    await store.finish(first)
    with pytest.raises(ToolEffectReadmissionRefused) as refused:
        await readmit(store, authority(replace(lease, lease_token="guessed-token")))
    assert refused.value.reason == "closed"
    # admit itself is unchanged: single use for every caller.
    with pytest.raises(ToolEffectReconciliationRequired):
        await admit(store)


@pytest.mark.parametrize("closed", [False, True], ids=["open", "closed"])
async def test_changed_request_on_readmission_conflicts(ledger, closed):
    """T7: the request digest is checked before any readmission condition."""
    store, deliveries, *_ = ledger
    fenced = await admit(store)
    if closed:
        await store.finish(fenced)
    before = await operation_row(store)
    granted = authority(await reclaimed_lease(deliveries))
    with pytest.raises(ToolEffectOperationConflict):
        await readmit(store, granted, request={**REQUEST, "input_digest": "changed-input"})
    assert await operation_row(store) == before
    with pytest.raises(ToolEffectReadmissionRefused) as refused:
        await readmit(store, granted)
    assert refused.value.reason == "spent"


@pytest.mark.parametrize("closed", [False, True], ids=["open", "closed"])
async def test_readmission_cap_ends_a_delivery_fenced_on_every_attempt(ledger, closed, caplog):
    """C3: at most N re-admissions per delivery, each one logged."""
    store, deliveries, _reopen, journal_on, _cleanup = ledger
    capped = await journal_on(store.database, max_claim_free_readmissions=2)
    attempt = await admit(capped)
    if closed:
        await capped.finish(attempt)
    caplog.set_level("WARNING", logger="kestrel_sovereign.tool_effect_store")
    lease = await reclaimed_lease(deliveries, claims=3)
    if closed:
        with pytest.raises(ToolEffectReadmissionRefused) as refused:
            await readmit(capped, authority(lease))
        assert refused.value.reason == "closed"
        return
    attempt = await readmit(capped, authority(lease))
    assert "re-admission 2 of at most 2" in caplog.text
    lease = await reclaim(deliveries, lease)
    with pytest.raises(ToolEffectReadmissionRefused) as refused:
        await readmit(capped, authority(lease))
    assert refused.value.reason == "cap"
    assert "re-admission cap reached" in caplog.text
    assert await operation_row(capped) == (attempt.attempt_id, "OPEN", 0)


@pytest.mark.parametrize("value", [-1, True, 1.5])
async def test_readmission_cap_must_be_a_non_negative_integer(ledger, value):
    store, *_ = ledger
    with pytest.raises(ValueError, match="readmission cap"):
        ToolEffectStore(store.database, scope=NativeRecipientScope(AGENT),
            max_claim_free_readmissions=value)
