"""Durable signal consumer contract: replay, scoped leasing, and retention."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from kestrel_sdk.signals import (
    RateLimit,
    RedactionPolicy,
    Signal,
    SignalMode,
    SourceRegistration,
    Status,
    Trust,
)

from kestrel_sovereign.agent.invocation import (
    InvocationCancelledError,
    InvocationSelfFencedError,
    bind_async_invocation,
)
from kestrel_sovereign.agent.request_lifecycle import (
    RequestCompletionDisposition,
    RequestLifecycleMixin,
)
from kestrel_sovereign.hold import (
    EffectiveHoldState,
    HoldEnforcementUnavailableError,
    HoldScope,
    HoldState,
)
from kestrel_sovereign.signals import (
    ACKNOWLEDGED,
    FAILED,
    INITIAL_RESERVED,
    LEASED,
    PENDING,
    RETRY,
    TERMINAL_ACKABLE,
    DurableAdmissionDisposition,
    DurableConsumerRegistration,
    DurableSignalStore,
    DurableSourceBoundary,
    OrderedLockManager,
    SignalDispatcher,
    SignalLogStore,
    SignalWithDurableCorrelation,
    SourceRegistry,
)
from kestrel_sovereign.signals import dispatcher as dispatcher_module
from kestrel_sovereign.signals.sources.a2a_task_submitted import (
    submitted_input_identity,
)
from kestrel_sovereign.signals.sources.channels import (
    DURABLE_COGNITION_CONSUMER_ID,
    DURABLE_COGNITION_MARKER,
    DURABLE_COGNITION_MARKER_VALUE,
    DURABLE_TERMINAL_CONSUMER_ID,
    DURABLE_TERMINAL_MARKER,
    DURABLE_TERMINAL_MARKER_VALUE,
    build_channel_message_registration,
)
from kestrel_sovereign.storage.db import SQLiteBackend
from kestrel_sovereign.storage.db.interface import QueryError, TransactionError
from kestrel_sovereign.storage.privacy_wrapper import DurablePersistenceGate
from tests.utils.virtual_clock import (
    advanceable_loop_clock,
    await_within_hang_guard,
    pinned_loop_clock,
)

# How long a test waits for work it set in motion before calling it hung. This
# bounds a deadlock, not the work: a passing run returns as soon as the awaited
# event fires. Enqueued durable cognition reaches ``process_input`` only after
# several SQLite worker-thread round trips, which a 1s budget did not cover in
# a loaded xdist worker (#3454, like #3447). It must stay well inside CI's 60s
# per-test timeout.
_HANG_GUARD_SECONDS = 30


class _Agent:
    def __init__(self, did: str):
        self._did = did
        self.tasks: list[asyncio.Task] = []
        self.action_calls = 0
        self.action_payloads: list[dict] = []
        self._durable_persistence_gate = DurablePersistenceGate()

    @property
    def did(self) -> str:
        return self._did

    async def process_input(self, prompt: str):
        return prompt

    def _get_durable_persistence_gate(self):
        """Mirror the production agent seam used by durable persistence."""
        return self._durable_persistence_gate

    def _track_background_task(self, coro, *, name: str, admission=None):
        from kestrel_sovereign._async_ownership import create_owned_task
        task = create_owned_task(coro, name=name, admission=admission)
        self.tasks.append(task)
        return task


def _held_state(agent_id: str) -> EffectiveHoldState:
    return EffectiveHoldState(
        host=None,
        agent=HoldState(
            scope=HoldScope.AGENT,
            target_id=agent_id,
            reason="maintenance",
            actor_id="did:sovereign:operator",
            set_at="2026-08-28T12:00:00+00:00",
            hold_receipt_id="hold:durable-test",
            revision=1,
        ),
    )


class _HoldSnapshots:
    def __init__(self, *snapshots: EffectiveHoldState) -> None:
        self.snapshots = list(snapshots)

    async def get_effective(self, _agent_id: str) -> EffectiveHoldState:
        if len(self.snapshots) > 1:
            return self.snapshots.pop(0)
        return self.snapshots[0]


class _FailingHoldRead:
    def __init__(self, *, fail_on: int) -> None:
        self.fail_on = fail_on
        self.reads = 0

    async def get_effective(self, _agent_id: str) -> EffectiveHoldState:
        self.reads += 1
        if self.reads == self.fail_on:
            raise RuntimeError("hold backend unavailable")
        return EffectiveHoldState(host=None, agent=None)


def _registration(agent: _Agent, source: str = "provider.message") -> SourceRegistration:
    async def handler(payload):
        agent.action_calls += 1
        agent.action_payloads.append(dict(payload))
        return {"handled": payload["message"]}

    def normalize(payload):
        # This represents a source-owned sanitizer/schema canonicalization.
        return {"message": str(payload["message"]).strip(), "workflow": str(payload["workflow"])}

    return SourceRegistration(
        name=source,
        schema=normalize,
        default_mode=SignalMode.ACTION,
        allowed_modes=frozenset({SignalMode.ACTION}),
        handler=handler,
        trust=Trust.TRUSTED,
        log_redaction=RedactionPolicy(summarize=lambda payload: "<redacted>"),
        retention_days=7,
    )


def _observe_writer_slot_request(backend: SQLiteBackend) -> asyncio.Event:
    """An event set once ``backend``'s next transaction asks for the writer slot.

    Every SQLite transaction takes the slot at ``BEGIN IMMEDIATE`` (#4040), so
    one contending with another connection's writer waits there, before its
    scope handoff or any other statement runs.
    """
    requested = asyncio.Event()
    connection = backend._connection
    execute = connection.execute

    def watching_execute(sql, *args, **kwargs):
        if sql == "BEGIN IMMEDIATE":
            requested.set()
        return execute(sql, *args, **kwargs)

    connection.execute = watching_execute
    return requested


def _signal(*, agent_id: str, source: str = "provider.message", message: str = " hello ", workflow: str = "wf-1") -> Signal:
    return Signal(
        source=source,
        kind="inbound",
        mode=SignalMode.ACTION,
        payload={"message": message, "workflow": workflow},
        target_agent=agent_id,
    )


async def _dispatcher(path, did: str):
    backend = SQLiteBackend(str(path))
    await backend.connect()
    log_store = SignalLogStore(backend)
    await log_store.initialize()
    agent = _Agent(did)
    registry = SourceRegistry()
    registry.register(_registration(agent))
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=log_store,
    )
    await dispatcher.initialize_durable_delivery()
    return backend, agent, dispatcher


@pytest.mark.asyncio
async def test_shutdown_preserves_pending_claim_until_attempt_neutral_recovery(tmp_path):
    """A close before cognition begins must not consume the only attempt."""
    path = tmp_path / "shutdown-before-cognition-begin.db"
    did = "did:agent:shutdown-before-begin"
    backend, agent, dispatcher = await _channel_dispatcher(path, did)
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}={DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=1,
    )
    signal = _channel_signal(did, "shutdown-before-begin")
    try:
        await dispatcher.register_durable_consumer(consumer)
        await dispatcher.durable_store.persist_signal(
            signal, agent_id=did, source_event_id="shutdown-before-begin",
            retention_days=1,
            caller_identity_factory=lambda: dispatcher._protect_durable_caller_identity(signal),
        )
        async with dispatcher._admit_durable_operation():
            delivery = await dispatcher.claim_durable_delivery_for_event(
                consumer_id=consumer.consumer_id, event_id=signal.id,
                executor_id=dispatcher._durable_delivery_owner,
            )
            assert delivery is not None
            dispatcher.shutdown()
            result = await dispatcher._route_durable_cognition_delivery(
                signal, dispatcher._registry.get(signal.source), time.monotonic(),
                persisted_event_id=signal.id, consumer_id=consumer.consumer_id,
                durable_admission=None, durable_created=False, use_live_signal=False,
                claimed_delivery=delivery,
            )
            assert result.status is Status.FAILED
            assert result.error == "Durable cognition admission closed for shutdown"
        await dispatcher.shutdown_durable_delivery()
        row = await backend.fetch_one(
            "SELECT status, attempts, last_error FROM durable_signal_deliveries "
            "WHERE consumer_id = ?", (consumer.consumer_id,),
        )
        assert row[0] == LEASED
        assert row[1] == 1
        assert row[2] == "cognition admission pending"
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)

    backend, agent, dispatcher = await _channel_dispatcher(path, did)
    calls = []

    async def complete(prompt):
        calls.append(prompt)
        return "handled"

    agent.process_input = complete
    try:
        [recovered] = await dispatcher.list_durable_deliveries()
        assert recovered.status == RETRY
        assert recovered.attempts == 0
        await dispatcher.register_durable_consumer(consumer)
        await dispatcher.start_durable_cognition_consumer(consumer.consumer_id)
        drainer = dispatcher._durable_cognition_drainers[consumer.consumer_id]
        await asyncio.wait_for(drainer, _HANG_GUARD_SECONDS)
        [settled] = await dispatcher.list_durable_deliveries()
        assert settled.status == ACKNOWLEDGED
        assert settled.attempts == 1
        assert len(calls) == 1
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


async def _close(backend, agent: _Agent) -> None:
    pending = [task for task in agent.tasks if not task.done()]
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    await backend.close()


async def _remove_sqlite_source_sequence_contract(backend: SQLiteBackend) -> None:
    """Restore the pre-#3006 event shape without touching event history."""

    await backend.execute(
        "DROP INDEX IF EXISTS idx_durable_signal_events_scope_sequence"
    )
    triggers = await backend.fetch_all(
        "SELECT name FROM sqlite_master WHERE type = 'trigger'"
    )
    for (name,) in triggers:
        if str(name).startswith(
            DurableSignalStore.SOURCE_SEQUENCE_GUARD_PREFIX
        ):
            quoted = '"' + str(name).replace('"', '""') + '"'
            await backend.execute(f"DROP TRIGGER {quoted}")
    await backend.execute(
        "ALTER TABLE durable_signal_events DROP COLUMN source_sequence"
    )
    await backend.execute("DROP TABLE durable_signal_source_sequences")
    await backend.execute("DROP TABLE durable_signal_source_sequence_recovery")
    await backend.execute("DROP TABLE durable_signal_source_sequence_high_water")
    await backend.execute("DROP TABLE durable_signal_source_sequence_seen")
    await backend.execute("DROP TABLE durable_signal_source_sequence_state")


def _channel_signal(agent_id: str, message_id: str) -> Signal:
    return Signal(
        source="channel.message",
        kind="inbound",
        mode=SignalMode.COGNITION,
        payload={
            DURABLE_COGNITION_MARKER: DURABLE_COGNITION_MARKER_VALUE,
            "message_id": message_id,
            "channel_type": "telegram",
            "sender": "555",
            "recipient": "42",
            "content": f"message {message_id}",
            "metadata": {},
        },
        target_agent=agent_id,
        caller="555",
        dedupe_key=f"telegram:{message_id}",
    )


async def _channel_dispatcher(path, did: str, *, rate_limit: RateLimit | None = None):
    backend = SQLiteBackend(str(path))
    await backend.connect()
    store = SignalLogStore(backend)
    await store.initialize()
    agent = _Agent(did)
    registry = SourceRegistry()
    registration = build_channel_message_registration()
    if rate_limit is not None:
        registration = replace(registration, rate_limit=rate_limit)
    registry.register(registration)
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=store,
    )
    await dispatcher.initialize_durable_delivery()
    return backend, agent, dispatcher


@pytest.mark.parametrize('ordinary_cleanup_failure', [False, True, 'bad_mode', 'changed_did'])
async def test_recovery_journal_admission_failure_settles_original_delivery_lease(tmp_path, monkeypatch, ordinary_cleanup_failure):
    from kestrel_sovereign._async_ownership import await_owned_task
    from kestrel_sovereign.execution_custody import is_execution_control_error
    path = tmp_path / 'actual-recovery-journal-admission.db'
    backend, agent, dispatcher = await _channel_dispatcher(path, 'did:agent:journal-admission')
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID, source='channel.message', agent_id=agent.did,
        correlation_selector=f'payload.{DURABLE_COGNITION_MARKER}={DURABLE_COGNITION_MARKER_VALUE}', max_attempts=0)
    async def leave_retry(prompt):
        raise OSError('actual original route failed before restart')
    agent.process_input = leave_retry
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(_channel_signal(agent.did, 'admission-recovery'),
            source_event_id='actual-journal-admission-recovery', consumer_id=consumer.consumer_id)
        assert (await handle.wait()).status is Status.FAILED
        assert (await dispatcher.list_durable_deliveries())[0].status == RETRY
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)
    # Wait for the actual one-second retry deadline; never rewrite leases or
    # clocks to manufacture a recoverable row.
    await asyncio.sleep(1.1)
    backend, agent, dispatcher = await _channel_dispatcher(path, 'did:agent:journal-admission')
    calls = []
    async def must_not_start(prompt):
        calls.append(prompt)
        return 'must not start before native audit admission'
    agent.process_input = must_not_start
    try:
        await dispatcher.register_durable_consumer(consumer)
        if ordinary_cleanup_failure:
            recover = dispatcher._signal_for_durable_retry
            class EqualIdentity(str):
                __hash__ = str.__hash__
                def __eq__(self, other):
                    return True
                def __ne__(self, other):
                    return False
            async def unsupported_recovery(*args, **kwargs):
                recovered = await recover(*args, **kwargs)
                if ordinary_cleanup_failure == 'bad_mode':
                    recovered.mode = 'cognition'
                elif ordinary_cleanup_failure == 'changed_did':
                    agent._did = EqualIdentity('did:agent:different-runtime')
                else:
                    recovered.payload['unsupported'] = object()
                return recovered
            monkeypatch.setattr(dispatcher, '_signal_for_durable_retry', unsupported_recovery)
            if ordinary_cleanup_failure is True:
                await backend.execute("CREATE TRIGGER refuse_actual_release BEFORE UPDATE ON durable_signal_deliveries WHEN OLD.status='leased' AND NEW.status!='leased' BEGIN SELECT RAISE(ABORT, 'actual release refused'); END")
        else:
            await backend.execute('CREATE TRIGGER unsupported_recovery_audit AFTER INSERT ON signal_log BEGIN SELECT 1; END')
        result = await await_owned_task(asyncio.create_task(dispatcher._drain_durable_cognition_consumer(consumer.consumer_id)))
        if ordinary_cleanup_failure is True:
            from kestrel_sovereign.execution_custody import _explicit_control_chain
            errors = tuple(_explicit_control_chain(result.error))
            assert any(isinstance(error, TypeError) for error in errors)
            assert any('actual release refused' in str(error) for error in errors), 'admission cleanup hid actual native release failure'
            assert not calls and not dispatcher._accepted_signal_outcomes
            await backend.execute('DROP TRIGGER refuse_actual_release')
            return
        assert is_execution_control_error(result.error)
        if ordinary_cleanup_failure == 'changed_did':
            assert not calls, 'foreign native DID was admitted through application equality'
            assert dispatcher._retained_cognition_control_debt, 'failed original-identity cleanup lost its exact lease debt'
            return
        (delivery,) = await dispatcher.list_durable_deliveries()
        assert delivery.attempts == 2 and not calls
        assert delivery.status == FAILED, 'journal admission failure stranded the original claimed delivery'
        assert delivery.lease_token is None and delivery.lease_owner is None
        assert delivery.is_terminal and delivery.acknowledged_at is None
        assert not dispatcher._accepted_signal_outcomes
    finally:
        agent._did = 'did:agent:journal-admission'
        await await_owned_task(asyncio.create_task(dispatcher.shutdown_durable_delivery()))
        await _close(backend, agent)


async def _a2a_submitted_dispatcher(path, did: str):
    from kestrel_sovereign.signals.sources.a2a_task_submitted import (
        build_a2a_task_submitted_registration,
    )

    backend = SQLiteBackend(str(path))
    await backend.connect()
    store = SignalLogStore(backend)
    await store.initialize()
    agent = _Agent(did)
    registry = SourceRegistry()
    registry.register(build_a2a_task_submitted_registration())
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=store,
    )
    await dispatcher.initialize_durable_delivery()
    return backend, agent, dispatcher


@pytest.mark.parametrize('public_handle', [False, True])
@pytest.mark.parametrize('release_failure', [False, True])
@pytest.mark.parametrize('phase', ['rehydrate', 'grouped_rehydrate', 'hold', 'begin', 'guard', 'begin_failure'])
async def test_cancelled_async_rehydration_releases_its_original_claim(tmp_path, monkeypatch, public_handle, release_failure, phase):
    await _assert_pre_route_claim(tmp_path, monkeypatch, public_handle, release_failure, phase)


@pytest.mark.parametrize('release_failure', [False, True])
async def test_recovered_first_hold_read_owns_original_claim(tmp_path, monkeypatch, release_failure):
    await _assert_pre_route_claim(tmp_path, monkeypatch, False, release_failure, 'initial_hold')


@pytest.mark.parametrize('release_failure', [False, True])
@pytest.mark.parametrize('published_before_refusal', [False, True])
async def test_failed_route_task_publication_owns_original_claim(tmp_path, monkeypatch, release_failure, published_before_refusal):
    await _assert_pre_route_claim(tmp_path, monkeypatch, False, release_failure,
                                  'publication_after' if published_before_refusal else 'publication_before')


@pytest.mark.parametrize('public_handle', [False, True])
async def test_route_publication_join_keeps_actual_caller_withdrawal(tmp_path, monkeypatch, public_handle):
    await _assert_pre_route_claim(tmp_path, monkeypatch, public_handle, False, 'publication_cancel')


@pytest.mark.parametrize('public_handle', [False, True])
async def test_route_cancelled_publication_does_not_observe_its_completed_original(tmp_path, monkeypatch, public_handle):
    await _assert_pre_route_claim(tmp_path, monkeypatch, public_handle, False, 'publication_cancel_source')


@pytest.mark.parametrize('public_handle', [False, True])
async def test_release_terminalization_keeps_caller_withdrawal_after_real_failed_cas(tmp_path, monkeypatch, public_handle):
    await _assert_pre_route_claim(tmp_path, monkeypatch, public_handle, True, 'terminal_cancel')


async def test_ack_lock_withdrawal_keeps_completed_route_claim_owned(tmp_path, monkeypatch):
    from kestrel_sovereign._async_ownership import await_owned_task
    backend, agent, dispatcher = await _channel_dispatcher(tmp_path / 'original-ack-lock.db', 'did:agent:ack-lock')
    consumer = DurableConsumerRegistration(consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source='channel.message', agent_id=agent.did, max_attempts=0)
    blocker_ready, release, ack_entered, ack_withdrawn = (asyncio.Event() for _ in range(4))
    blockers, effects = [], []
    handle = None
    async def hold_actual_transaction():
        async with backend.transaction():
            await backend.execute('INSERT INTO original_ack_blocker VALUES (1)')
            blocker_ready.set()
            await release.wait()
    async def effect(prompt):
        effects.append(prompt)
        blockers.append(asyncio.create_task(hold_actual_transaction()))
        await blocker_ready.wait()
        return 'genuine completed cognition'
    agent.process_input = effect
    original_ack = dispatcher.ack_durable_delivery
    async def observe_ack(*args, **kwargs):
        ack_entered.set()
        try:
            return await original_ack(*args, **kwargs)
        except asyncio.CancelledError:
            ack_withdrawn.set()
            raise
    monkeypatch.setattr(dispatcher, 'ack_durable_delivery', observe_ack)
    try:
        await backend.execute('CREATE TABLE original_ack_blocker (value INTEGER)')
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(_channel_signal(agent.did, 'original-ack-lock'),
            source_event_id='original-ack-lock', consumer_id=consumer.consumer_id)
        await asyncio.wait_for(ack_entered.wait(), 5)
        assert effects and blockers and not blockers[0].done()
        handle.task.cancel('actual withdrawal before original ACK obtains native write lock')
        await asyncio.wait_for(ack_withdrawn.wait(), 5)
        release.set()
        for blocker in blockers:
            assert (await await_owned_task(blocker)).error is None
        outcome = await await_owned_task(handle.task)
        assert outcome.error is not None
        delivery, = await dispatcher.list_durable_deliveries()
        assert delivery.status == RETRY and delivery.lease_expires_at is None, 'completed routing Task was mistaken for a claim settlement owner during ACK withdrawal'
    finally:
        release.set()
        for blocker in blockers:
            await await_owned_task(blocker)
        if handle is not None:
            await await_owned_task(handle.task)
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


async def test_rehydration_release_denial_retains_exact_claim_debt(tmp_path, monkeypatch):
    await _assert_pre_route_claim(tmp_path, monkeypatch, False, False, 'revoked_rehydrate')


async def test_cancelled_unstarted_public_resident_settles_original_claim(tmp_path):
    from kestrel_sovereign._async_ownership import await_owned_task
    from tests.unit.test_host_context_native_cleanup import _actual_operation
    backend, agent, dispatcher = await _channel_dispatcher(tmp_path / 'unstarted-resident.db', 'did:agent:unstarted-resident')
    consumer = DurableConsumerRegistration(consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source='channel.message', agent_id=agent.did, max_attempts=0)
    loop = asyncio.get_running_loop()
    previous = loop.get_task_factory()
    accepted, effects = [], []
    handle = None
    async def effect(prompt):
        effects.append(prompt)
        return 'genuine effect'
    agent.process_input = effect
    def factory(loop, coroutine, **kwargs):
        operation = _actual_operation(coroutine)
        task = previous(loop, coroutine, **kwargs) if previous else asyncio.Task(coroutine, loop=loop, **kwargs)
        # Cancel the physical task before its admission wrapper can call the
        # resident closure. That closure is not itself a scheduled coroutine.
        frame = getattr(operation, 'cr_frame', None)
        resident = frame.f_locals.get('operation') if frame is not None else None
        if (getattr(getattr(operation, 'cr_code', None), 'co_qualname', '')
                == 'SignalDispatcher._run_with_lent_durable_admission'
                and getattr(resident, '__name__', '') == 'resident_delivery'):
            accepted.append(task)
            task.cancel('actual lifecycle withdrawal before resident startup')
        return task
    try:
        await dispatcher.register_durable_consumer(consumer)
        loop.set_task_factory(factory)
        handle = await dispatcher.enqueue_durable_cognition(_channel_signal(agent.did, 'unstarted-resident'),
            source_event_id='original-unstarted-resident', consumer_id=consumer.consumer_id)
        outcome = await await_owned_task(handle.task)
        assert accepted and all(task.done() for task in accepted) and not effects
        assert outcome.error is not None
        delivery, = await dispatcher.list_durable_deliveries()
        assert delivery.status == RETRY and delivery.lease_expires_at is None, 'unstarted accepted resident abandoned its actual native claim'
    finally:
        loop.set_task_factory(previous)
        if handle is not None:
            await await_owned_task(handle.task)
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


async def _assert_pre_route_claim(tmp_path, monkeypatch, public_handle, release_failure, phase):
    import time
    from kestrel_sovereign._async_ownership import await_owned_task
    from kestrel_sovereign.execution_custody import _explicit_control_chain
    from kestrel_sovereign.privacy import get_privacy_preset
    backend, agent, dispatcher = await _channel_dispatcher(tmp_path / 'cancelled-rehydrate.db', 'did:agent:rehydration')
    source = 'test.async-rehydration' if public_handle else 'channel.message'
    agent.privacy_config = get_privacy_preset('normal' if public_handle else 'ephemeral')
    agent.durable_rehydratable_sources = frozenset({source})
    if public_handle:
        # A privacy-elided channel redelivery must use its MAC-verified live
        # envelope, not a recovery hook. Exercise the supported generic source
        # hook through a REAL public handle rather than bypassing that policy.
        dispatcher._registry.register(replace(build_channel_message_registration(), name=source))
    consumer = DurableConsumerRegistration(consumer_id='test.rehydration-cognition' if public_handle else DURABLE_COGNITION_CONSUMER_ID,
        source=source, agent_id=agent.did, max_attempts=0)
    entered, release = asyncio.Event(), asyncio.Event()
    task = None
    accepted = []
    publication_error = (asyncio.CancelledError('actual publication-source cancellation')
                         if phase == 'publication_cancel_source' else
                         RuntimeError('actual route close_unstarted publication refused'))
    join_error = RuntimeError('actual original publication reconciliation observer refused')
    loop, previous_factory = asyncio.get_running_loop(), asyncio.get_running_loop().get_task_factory()
    if phase.startswith('publication_'):
        from tests.unit.test_host_context_native_cleanup import _actual_operation
        class RefusePublication(asyncio.Task):
            refused = False
            join_refused = False
            def add_done_callback(self, callback, *args, **kwargs):
                if not self.refused and getattr(callback, '__name__', '') == 'close_unstarted':
                    self.refused = True
                    if phase == 'publication_after':
                        super().add_done_callback(callback, *args, **kwargs)
                    if phase == 'publication_cancel':
                        asyncio.current_task().cancel('actual caller withdrawal during physical publication reconciliation')
                    raise publication_error
                return super().add_done_callback(callback, *args, **kwargs)
            def remove_done_callback(self, callback):
                if phase == 'publication_cancel_source' and not self.join_refused and getattr(callback, '__name__', '') == 'mark_complete':
                    self.join_refused = True
                    raise join_error
                return super().remove_done_callback(callback)
        def factory(loop, coroutine, **kwargs):
            operation = _actual_operation(coroutine)
            if getattr(getattr(operation, 'cr_code', None), 'co_name', '') == 'route_durable_cognition':
                original_task = RefusePublication(coroutine, loop=loop, **kwargs)
                accepted.append(original_task)
                entered.set()
                return original_task
            return previous_factory(loop, coroutine, **kwargs) if previous_factory else asyncio.Task(coroutine, loop=loop, **kwargs)
        loop.set_task_factory(factory)
    recovered = False
    scope = None
    if phase == 'revoked_rehydrate':
        from kestrel_sovereign.execution_custody import ExecutionCustody
        from tests.unit.test_signal_outcome_terminal_custody import _OriginalWork
        scope = ExecutionCustody(_OriginalWork())
    async def withdraw_here():
        entered.set()
        await release.wait()
    if phase == 'initial_hold':
        original_held = dispatcher._agent_is_held
        async def first_hold():
            # Registration/claim acquisition also reads Hold. Block only
            # AFTER the genuine native claim exists, at recovered routing.
            if task is not None and asyncio.current_task() is task:
                deliveries = await dispatcher.list_durable_deliveries()
                if any(delivery.status == LEASED and delivery.lease_token for delivery in deliveries):
                    await withdraw_here()
            return await original_held()
        monkeypatch.setattr(dispatcher, '_agent_is_held', first_hold)
    async def rehydrate(event, *, dispatch_signal):
        nonlocal recovered
        if phase in ('rehydrate', 'grouped_rehydrate', 'revoked_rehydrate'):
            try:
                await withdraw_here()
            except asyncio.CancelledError as cancellation:
                if phase != 'grouped_rehydrate':
                    raise
                try:
                    await backend.execute('INSERT INTO recovery_failure VALUES (1)')
                except Exception as native_error:
                    raise BaseExceptionGroup('actual recovery SQL failure and withdrawal', [native_error, cancellation]) from None
                raise AssertionError('native duplicate INSERT unexpectedly succeeded')
        recovered = True
        signal = replace(_channel_signal(agent.did, 'rehydrated-original'), source=source)
        if phase == 'terminal_cancel':
            signal.payload['unsupported_original_admission'] = object()
        return signal
    agent.rehydrate_durable_cognition_signal = rehydrate
    from kestrel_sovereign import hold as hold_module
    original_hold = hold_module.get_effective_hold_state
    async def hold(*args, **kwargs):
        if (phase == 'hold' and recovered) or (phase == 'initial_hold' and not recovered):
            await withdraw_here()
        return await original_hold(*args, **kwargs)
    monkeypatch.setattr(hold_module, 'get_effective_hold_state', hold)
    if phase == 'terminal_cancel':
        original_terminal = dispatcher._apply_cognition_control_terminal
        async def observe_actual_terminal(delivery, error):
            result = await original_terminal(delivery, error)
            entered.set()  # The real exact-token FAILED CAS has committed.
            await release.wait()
            return result
        monkeypatch.setattr(dispatcher, '_apply_cognition_control_terminal', observe_actual_terminal)
    for method, selected in [('_begin_durable_cognition_execution', 'begin'), ('_hold_durable_cognition_stop_completion', 'guard')]:
        if phase == selected or (phase == 'begin_failure' and selected == 'begin'):
            original_method = getattr(dispatcher, method)
            async def paused(*args, **kwargs):
                if phase == 'begin_failure':
                    entered.set()
                    return await backend.execute('INSERT INTO recovery_failure VALUES (1)')
                await withdraw_here()
                return await original_method(*args, **kwargs)
            monkeypatch.setattr(dispatcher, method, paused)
    try:
        await backend.execute('CREATE TABLE recovery_failure (id INTEGER PRIMARY KEY)')
        await backend.execute('INSERT INTO recovery_failure VALUES (1)')
        await dispatcher.register_durable_consumer(consumer)
        live = replace(_channel_signal(agent.did, 'cancel-rehydrate'), source=source)
        persisted = await dispatcher._durable_store.persist_signal(live, agent_id=agent.did,
            source_event_id='cancel-rehydrate-original', retention_days=7, caller_identity=None)
        if release_failure:
            condition = "NEW.status='retry'" if phase == 'terminal_cancel' else "NEW.status!='leased'"
            await backend.execute("CREATE TRIGGER refuse_cancel_recovery_release BEFORE UPDATE ON durable_signal_deliveries WHEN OLD.status='leased' AND "+condition+" BEGIN SELECT RAISE(ABORT, 'actual cancelled recovery release refused'); END")
        if public_handle:
            handle = await dispatcher.enqueue_durable_cognition(live,
                source_event_id='cancel-rehydrate-original', consumer_id=consumer.consumer_id)
            task = handle.task
        else:
            delivery = await dispatcher.claim_durable_delivery_for_event(consumer_id=consumer.consumer_id,
                event_id=persisted.event_id, executor_id=dispatcher._durable_delivery_owner)
            seed = dispatcher._durable_retry_seed(delivery.event)
            from contextlib import nullcontext
            from kestrel_sovereign.execution_custody import bind_execution_runtime
            with bind_execution_runtime(SimpleNamespace(_execution_custody=scope)) if scope is not None else nullcontext():
                task = asyncio.create_task(dispatcher._route_durable_cognition_delivery(seed,
                    dispatcher._registry.get(seed.source), time.monotonic(), persisted_event_id=delivery.event_id,
                    consumer_id=consumer.consumer_id, durable_admission=None, durable_created=False,
                    use_live_signal=False, claimed_delivery=delivery))
        await asyncio.wait_for(entered.wait(), 5)
        if phase != 'begin_failure' and not phase.startswith('publication_'):
            if scope is not None:
                scope.revoke('actual runtime withdrawal before original claim release')
            task.cancel('actual caller withdrawal during source rehydration')
            if phase == 'terminal_cancel':
                await asyncio.sleep(0)
                release.set()
        outcome = await await_owned_task(task)
        errors = tuple(_explicit_control_chain(outcome.error))
        if phase.startswith('publication_'):
            assert accepted and all(original.done() for original in accepted)
            assert publication_error in errors, 'original callback-publication refusal was not retained'
            if phase == 'publication_cancel':
                assert any(isinstance(error, asyncio.CancelledError) for error in errors), 'actual join withdrawal disappeared from public outcome'
                assert not isinstance(outcome.error, Exception), 'ordinary publication failure demoted actual withdrawal'
            if phase == 'publication_cancel_source':
                # The accepted route has already physically settled. A new
                # observer would manufacture cleanup debt after completion.
                assert not any(original.join_refused for original in accepted), (
                    'Completed route cancellation attempted redundant observer cleanup')
                assert join_error not in errors, 'Completed original gained an unneeded observer failure'
        elif phase != 'begin_failure':
            assert any(isinstance(error, asyncio.CancelledError) for error in errors)
        elif not release_failure:
            assert outcome.error is None and outcome.result.status == Status.FAILED
        if phase == 'terminal_cancel':
            assert any(isinstance(error, asyncio.CancelledError) for error in errors), 'successful terminalization erased this caller withdrawal'
            assert not isinstance(outcome.error, Exception), 'terminalizer demoted actual withdrawal into an ordinary failure'
            row, = await dispatcher.list_durable_deliveries()
            assert row.status == FAILED and row.lease_expires_at is None
            assert not dispatcher._retained_cognition_control_debt
        elif phase == 'revoked_rehydrate':
            from kestrel_sovereign.execution_custody import is_execution_control_error
            assert is_execution_control_error(outcome.error)
            debt = dispatcher._retained_cognition_control_debt.get(delivery.delivery_id)
            assert debt is not None and debt[0].lease_token == delivery.lease_token, 'authority-denied release forgot its exact original claim debt'
        elif release_failure:
            assert any('actual cancelled recovery release refused' in str(error) for error in errors), 'rehydration cancellation hid native release failure'
            await backend.execute('DROP TRIGGER refuse_cancel_recovery_release')
        else:
            (delivery,) = await dispatcher.list_durable_deliveries()
            assert delivery.status == RETRY, 'rehydration withdrawal left the physically finished claim leased'
            assert delivery.lease_expires_at is None
    finally:
        loop.set_task_factory(previous_factory)
        release.set()
        if task is not None:
            await await_owned_task(task)
        if release_failure:
            await backend.execute('DROP TRIGGER IF EXISTS refuse_cancel_recovery_release')
        await await_owned_task(asyncio.create_task(dispatcher.shutdown_durable_delivery()))
        await _close(backend, agent)


async def _assert_sync_shutdown_drained(
    backend: SQLiteBackend,
    agent: _Agent,
    dispatcher: SignalDispatcher,
    completion: asyncio.Task[None],
) -> None:
    """Verify the sync seam reached the normal durable teardown terminal state."""
    from tests.utils.aiosqlite_workers import aiosqlite_worker

    await asyncio.wait_for(completion, timeout=1.0)
    owner = await backend.fetch_one(
        "SELECT stopped_at FROM durable_signal_runtime_owners "
        "WHERE agent_id = ? AND owner_id = ?",
        (agent.did, dispatcher._durable_delivery_owner),
    )
    assert owner is not None and owner[0] is not None
    assert dispatcher._durable_runtime_owner_registered is False
    assert dispatcher._durable_runtime_owner_registration_started is False
    assert dispatcher._durable_active_admissions == 0
    assert dispatcher._durable_admissions_drained.is_set()
    assert dispatcher._transient_durable_handoffs == {}
    assert dispatcher._transient_durable_handoff_timers == {}
    assert dispatcher._post_commit_reservation_repairs == set()
    assert dispatcher._runtime_owner_heartbeat_timer is None
    assert dispatcher._runtime_owner_heartbeat_task is None
    assert all(task.done() for task in agent.tasks)
    assert await backend.fetch_val(
        "SELECT COUNT(*) FROM durable_signal_deliveries "
        "WHERE status = 'initial_reserved'"
    ) == 0

    connection = backend._connection
    assert connection is not None
    worker = aiosqlite_worker(connection)
    await backend.close()
    assert not worker.is_alive()


async def _finish_sync_shutdown_test(
    backend: SQLiteBackend,
    agent: _Agent,
    dispatcher: SignalDispatcher,
) -> None:
    """Join a sync-started teardown before an assertion failure closes SQLite."""
    if dispatcher._durable_shutdown_completion is not None:
        await dispatcher.shutdown_durable_delivery()
    elif not dispatcher._durable_shutdown:
        await dispatcher.shutdown_durable_delivery()
    if backend._connection is not None:
        await _close(backend, agent)


async def _assert_late_durable_calls_fail_safely(
    dispatcher: SignalDispatcher,
    *,
    agent: _Agent,
    consumer: DurableConsumerRegistration,
) -> None:
    """Assert every public durable entry point is closed before store access."""
    with pytest.raises(RuntimeError, match="shutting down"):
        await dispatcher.initialize_durable_delivery()
    with pytest.raises(RuntimeError, match="shutting down"):
        await dispatcher.register_durable_consumer(consumer)
    with pytest.raises(RuntimeError, match="shutting down"):
        await dispatcher.capture_durable_source_boundary(source=consumer.source)
    with pytest.raises(RuntimeError, match="shutting down"):
        await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="late-worker"
        )
    with pytest.raises(RuntimeError, match="shutting down"):
        await dispatcher.ack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id="late-delivery",
            lease_token="late-token",
        )
    with pytest.raises(RuntimeError, match="shutting down"):
        await dispatcher.nack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id="late-delivery",
            lease_token="late-token",
            error="late",
        )
    with pytest.raises(RuntimeError, match="shutting down"):
        await dispatcher.list_durable_deliveries()
    with pytest.raises(RuntimeError, match="shutting down"):
        await dispatcher.purge_expired_durable_deliveries()

    result = await dispatcher.dispatch_signal(
        _signal(agent_id=agent.did, message="late-dispatch")
    )
    assert result.status is Status.FAILED
    assert result.error == "Durable signal delivery is shutting down"

    handle = await dispatcher.enqueue_signal(
        _signal(agent_id=agent.did, message="late-enqueue")
    )
    enqueued = await handle.task
    assert enqueued.status is Status.FAILED
    assert enqueued.error == "Durable signal delivery is shutting down"


@pytest.mark.asyncio
async def test_committed_signal_replays_after_restart_with_normalized_payload(tmp_path):
    path = tmp_path / "durable.db"
    backend, agent, dispatcher = await _dispatcher(path, "did:agent:one")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait",
        source="provider.message",
        agent_id=agent.did,
        correlation_selector="payload.workflow=wf-1",
    )
    await dispatcher.register_durable_consumer(consumer)

    result = await dispatcher.dispatch_signal(
        _signal(agent_id=agent.did), source_event_id="provider-evt-1"
    )
    assert result.status is Status.OK
    await _close(backend, agent)  # Simulates a process death before claim/ack.

    backend2, agent2, dispatcher2 = await _dispatcher(path, "did:agent:one")
    await dispatcher2.register_durable_consumer(consumer)  # startup is idempotent
    delivery = await dispatcher2.claim_durable_delivery(
        consumer_id="workflow-wait", executor_id="workflow-runner-1"
    )
    assert delivery is not None
    assert delivery.status == LEASED
    assert delivery.event.payload == {"message": "hello", "workflow": "wf-1"}
    assert delivery.source_sequence == delivery.event.source_sequence == 1
    assert delivery.event.causation_chain[-1]["signal_id"] == result.signal_id
    assert await dispatcher2.ack_durable_delivery(
        consumer_id="workflow-wait",
        delivery_id=delivery.delivery_id,
        lease_token=delivery.lease_token,
    )
    assert (await dispatcher2.list_durable_deliveries())[0].status == ACKNOWLEDGED
    await _close(backend2, agent2)


@pytest.mark.asyncio
async def test_public_source_boundary_orders_ingress_without_timestamps(tmp_path):
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "source-boundary.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait",
        source="provider.message",
        agent_id=agent.did,
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        before = await dispatcher.capture_durable_source_boundary(
            source=consumer.source
        )
        assert isinstance(before, DurableSourceBoundary)
        assert (before.agent_id, before.source, before.sequence) == (
            agent.did,
            consumer.source,
            0,
        )

        await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did), source_event_id="boundary:first"
        )
        first = (await dispatcher.list_durable_deliveries())[0]
        assert first.source_sequence == 1
        assert before.is_event_eligible(first.event)

        between = await dispatcher.capture_durable_source_boundary(
            source=consumer.source
        )
        assert between.sequence == first.source_sequence
        assert not between.is_event_eligible(first.event)

        await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did, message="second"),
            source_event_id="boundary:second",
        )
        second = (await dispatcher.list_durable_deliveries())[-1]
        assert second.source_sequence == 2
        assert between.is_event_eligible(second.event)

        # Deliberately skewing the process clock cannot affect eligibility.
        skewed_first = replace(first.event, committed_at=second.event.committed_at)
        skewed_second = replace(second.event, committed_at=first.event.committed_at)
        assert not between.is_event_eligible(skewed_first)
        assert between.is_event_eligible(skewed_second)
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


def test_source_boundary_record_round_trips_through_json_and_rejects_drift():
    """Workflow storage can rehydrate the full authority-scoped boundary."""

    boundary = DurableSourceBoundary(
        agent_id="did:agent:boundary-record",
        source="provider.message",
        sequence=17,
    )
    rehydrated = DurableSourceBoundary.from_dict(
        json.loads(json.dumps(boundary.to_dict()))
    )
    assert rehydrated == boundary

    with pytest.raises(ValueError, match="unsupported"):
        DurableSourceBoundary.from_dict(
            {
                "version": 2,
                "agent_id": boundary.agent_id,
                "source": boundary.source,
                "sequence": boundary.sequence,
            }
        )
    with pytest.raises(ValueError, match="unsupported"):
        DurableSourceBoundary.from_dict(
            {
                "version": 1,
                "agent_id": boundary.agent_id,
                "source": boundary.source,
                "sequence": boundary.sequence,
                "unexpected": True,
            }
        )


@pytest.mark.asyncio
async def test_sqlite_high_water_survives_newest_purge_and_exact_row_loss(tmp_path):
    """The exact review ordering cannot repair to retained max and reuse 3."""

    path = tmp_path / "source-boundary-independent-high-water.db"
    backend = SQLiteBackend(str(path))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:independent-high-water"
    source = "provider.message"
    persisted = [
        await store.persist_signal(
            _signal(agent_id=agent_id, message=f"event-{index}"),
            agent_id=agent_id,
            source_event_id=f"independent-high-water:{index}",
            retention_days=7,
        )
        for index in range(3)
    ]
    assert [item.source_sequence for item in persisted] == [1, 2, 3]

    await backend.execute(
        "UPDATE durable_signal_events SET retention_until = ? WHERE event_id = ?",
        (
            store.to_timestamp_param(
                datetime.now(timezone.utc) - timedelta(seconds=1)
            ),
            persisted[2].event_id,
        ),
    )
    assert len(await store.purge_expired(agent_id=agent_id)) == 1
    for relation in (
        store.SOURCE_SEQUENCE_SEEN,
        store.SOURCE_SEQUENCES,
        store.SOURCE_SEQUENCE_RECOVERY,
    ):
        await backend.execute(
            f"DELETE FROM {relation} WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        )
    assert await backend.fetch_val(
        "SELECT high_water_sequence "
        "FROM durable_signal_source_sequence_high_water "
        "WHERE agent_id = ? AND source = ?",
        (agent_id, source),
    ) == 3
    await backend.close()

    restarted_backend = SQLiteBackend(str(path))
    await restarted_backend.connect()
    restarted = DurableSignalStore(restarted_backend)
    try:
        await restarted.initialize()
        assert (
            await restarted.capture_source_boundary(
                agent_id=agent_id, source=source
            )
        ).sequence == 3
        assert (
            await restarted.persist_signal(
                _signal(agent_id=agent_id, message="must-be-four"),
                agent_id=agent_id,
                source_event_id="independent-high-water:after-restart",
                retention_days=7,
            )
        ).source_sequence == 4
        assert (
            await restarted.capture_source_boundary(
                agent_id="did:agent:other", source=source
            )
        ).sequence == 0
    finally:
        await restarted_backend.close()


@pytest.mark.asyncio
async def test_sqlite_fails_closed_when_all_exact_evidence_is_lost(tmp_path):
    """Retained maximum 2 cannot prove that purged sequence 3 never existed."""

    backend = SQLiteBackend(str(tmp_path / "source-boundary-all-exact-loss.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:all-exact-loss"
    source = "provider.message"
    try:
        persisted = [
            await store.persist_signal(
                _signal(agent_id=agent_id, message=f"event-{index}"),
                agent_id=agent_id,
                source_event_id=f"all-exact-loss:{index}",
                retention_days=7,
            )
            for index in range(3)
        ]
        await backend.execute(
            "UPDATE durable_signal_events SET retention_until = ? "
            "WHERE event_id = ?",
            (
                store.to_timestamp_param(
                    datetime.now(timezone.utc) - timedelta(seconds=1)
                ),
                persisted[2].event_id,
            ),
        )
        assert len(await store.purge_expired(agent_id=agent_id)) == 1
        for relation in (
            store.SOURCE_SEQUENCE_SEEN,
            store.SOURCE_SEQUENCES,
            store.SOURCE_SEQUENCE_RECOVERY,
            store.SOURCE_SEQUENCE_HIGH_WATER,
        ):
            await backend.execute(
                f"DELETE FROM {relation} WHERE agent_id = ? AND source = ?",
                (agent_id, source),
            )

        with pytest.raises(
            TransactionError,
            match="retained history exceeds every independent high-water",
        ):
            await store.capture_source_boundary(agent_id=agent_id, source=source)
        assert await backend.fetch_val(
            "SELECT COUNT(*) FROM durable_signal_source_sequences "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        ) == 0
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_source_sequences_are_isolated_by_source_and_dispatcher_agent(tmp_path):
    path = tmp_path / "source-boundary-scope.db"
    backend_a, agent_a, dispatcher_a = await _dispatcher(path, "did:agent:a")
    backend_b, agent_b, dispatcher_b = await _dispatcher(path, "did:agent:b")
    dispatcher_a._registry.register(_registration(agent_a, "provider.other"))
    try:
        await dispatcher_a.register_durable_consumer(
            DurableConsumerRegistration(
                consumer_id="agent-a-message",
                source="provider.message",
                agent_id=agent_a.did,
            )
        )
        await dispatcher_a.dispatch_signal(
            _signal(agent_id=agent_a.did), source_event_id="scope:a"
        )
        delivery = (await dispatcher_a.list_durable_deliveries())[0]

        assert (
            await dispatcher_a.capture_durable_source_boundary(
                source="provider.message"
            )
        ).sequence == 1
        assert (
            await dispatcher_a.capture_durable_source_boundary(
                source="provider.other"
            )
        ).sequence == 0
        boundary_b = await dispatcher_b.capture_durable_source_boundary(
            source="provider.message"
        )
        assert boundary_b.sequence == 0
        with pytest.raises(ValueError, match="same agent_id and source"):
            boundary_b.is_event_eligible(delivery.event)
    finally:
        await dispatcher_a.shutdown_durable_delivery()
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_a, agent_a)
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_registration_backfill_retains_committed_source_sequences(tmp_path):
    backend = SQLiteBackend(str(tmp_path / "source-boundary-backfill.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:backfill"
    try:
        persisted = [
            await store.persist_signal(
                _signal(agent_id=agent_id, message=f"event-{index}"),
                agent_id=agent_id,
                source_event_id=f"backfill:{index}",
                retention_days=7,
            )
            for index in range(2)
        ]
        assert [item.source_sequence for item in persisted] == [1, 2]
        boundary = await store.capture_source_boundary(
            agent_id=agent_id, source="provider.message"
        )

        registration = DurableConsumerRegistration(
            consumer_id="late-workflow",
            source="provider.message",
            agent_id=agent_id,
        )
        await store.register_consumer(registration)
        first_backfill = await store.list_deliveries(
            agent_id=agent_id, consumer_id=registration.consumer_id
        )
        await store.register_consumer(registration)
        second_backfill = await store.list_deliveries(
            agent_id=agent_id, consumer_id=registration.consumer_id
        )
        assert sorted(item.source_sequence for item in first_backfill) == [1, 2]
        assert sorted(item.source_sequence for item in second_backfill) == [1, 2]
        assert all(not boundary.is_event_eligible(item.event) for item in first_backfill)
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_additive_migration_backfills_existing_rows_without_rewriting_them(
    tmp_path, monkeypatch
):
    backend = SQLiteBackend(str(tmp_path / "source-boundary-migration.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:migration"
    try:
        event_ids = []
        for index in range(2):
            persisted = await store.persist_signal(
                _signal(agent_id=agent_id, message=f"legacy-{index}"),
                agent_id=agent_id,
                source_event_id=f"legacy:{index}",
                retention_days=7,
            )
            event_ids.append(persisted.event_id)

        # Recreate the pre-0.53.3 additive shape without touching any event
        # payload, identity, delivery, or timestamp column.
        await _remove_sqlite_source_sequence_contract(backend)

        migrated = DurableSignalStore(backend)
        await migrated.initialize()
        rows = await backend.fetch_all(
            "SELECT event_id, source_sequence FROM durable_signal_events "
            "WHERE agent_id = ? AND source = ? ORDER BY source_sequence",
            (agent_id, "provider.message"),
        )
        assert [row[0] for row in rows] == sorted(event_ids)
        assert [int(row[1]) for row in rows] == [1, 2]
        assert (
            await migrated.capture_source_boundary(
                agent_id=agent_id, source="provider.message"
            )
        ).sequence == 2

        # Bootstrap is idempotent: the two SQLite triggers are durable schema
        # evidence that the nullable additive column was fully backfilled. A
        # later process takes the catalog fast path without scanning history.
        second_boot = DurableSignalStore(backend)
        forbidden_backfill = AsyncMock(
            side_effect=AssertionError("completed SQLite migration rescanned history")
        )
        monkeypatch.setattr(
            second_boot, "_backfill_source_sequences", forbidden_backfill
        )
        await second_boot.initialize()
        forbidden_backfill.assert_not_awaited()
        second_state = await second_boot._source_sequence_schema_state()
        assert second_state.enforced and second_state.fence_exists
        assert await backend.fetch_all(
            "SELECT event_id, source_sequence FROM durable_signal_events "
            "WHERE agent_id = ? AND source = ? ORDER BY source_sequence",
            (agent_id, "provider.message"),
        ) == rows

        # The completed additive migration is also a mixed-version fence: an
        # older writer that omits the new column must fail, never create a row
        # whose later backfill could move it across an already-captured bound.
        with pytest.raises(QueryError, match="source sequence is required"):
            await backend.execute(
                """
                INSERT OR IGNORE INTO durable_signal_events (
                    event_id, source_event_id, agent_id, target_agent, source,
                    kind, mode, payload, session_id, caller_identity,
                    visibility, urgency, dedupe_key, causation_chain,
                    arrived_at, committed_at, retention_until
                )
                SELECT ?, ?, agent_id, target_agent, source, kind, mode,
                       payload, session_id, caller_identity, visibility,
                       urgency, dedupe_key, causation_chain, arrived_at,
                       committed_at, retention_until
                FROM durable_signal_events
                WHERE event_id = ?
                """,
                ("legacy-writer-event", "legacy-writer-source-event", event_ids[0]),
            )
        assert (
            await backend.fetch_val(
                "SELECT COUNT(*) FROM durable_signal_events "
                "WHERE event_id = 'legacy-writer-event'"
            )
            == 0
        )
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_partial_migration_uses_set_backfill_and_repairs_scope_maxima(
    tmp_path, monkeypatch
):
    """Migration repairs max(counter, history) without per-event writes."""

    backend = SQLiteBackend(str(tmp_path / "source-boundary-partial.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_a = "did:agent:migration-a"
    agent_b = "did:agent:migration-b"
    source = "provider.message"
    other_source = "provider.other"
    dispatcher = None
    dispatcher_agent = None
    try:
        agent_a_events = [
            await store.persist_signal(
                _signal(agent_id=agent_a, message=f"legacy-a-{index}"),
                agent_id=agent_a,
                source_event_id=f"legacy-a:{index}",
                retention_days=7,
            )
            for index in range(3)
        ]
        agent_b_event = await store.persist_signal(
            _signal(agent_id=agent_b, message="legacy-b"),
            agent_id=agent_b,
            source_event_id="legacy-b:0",
            retention_days=7,
        )
        other_source_event = await store.persist_signal(
            _signal(agent_id=agent_a, source=other_source, message="legacy-other"),
            agent_id=agent_a,
            source_event_id="legacy-other:0",
            retention_days=7,
        )
        await _remove_sqlite_source_sequence_contract(backend)

        # Persist a real partially migrated schema: the nullable column and
        # counter table exist, one scope has historical sequence evidence, and
        # two counters disagree with history in opposite directions.
        await backend.execute(
            "ALTER TABLE durable_signal_events ADD COLUMN source_sequence BIGINT"
        )
        await backend.execute(
            """
            CREATE TABLE durable_signal_source_sequences (
                agent_id TEXT NOT NULL,
                source TEXT NOT NULL,
                current_sequence BIGINT NOT NULL,
                PRIMARY KEY (agent_id, source),
                CHECK (current_sequence >= 0)
            )
            """
        )
        await backend.execute(
            "UPDATE durable_signal_events SET source_sequence = 7 "
            "WHERE event_id = ?",
            (min(item.event_id for item in agent_a_events),),
        )
        await backend.execute(
            "INSERT INTO durable_signal_source_sequences "
            "(agent_id, source, current_sequence) VALUES (?, ?, ?)",
            (agent_a, source, 3),
        )
        await backend.execute(
            "INSERT INTO durable_signal_source_sequences "
            "(agent_id, source, current_sequence) VALUES (?, ?, ?)",
            (agent_a, other_source, 11),
        )

        original_execute = backend.execute
        executed_sql: list[str] = []

        async def recording_execute(query, params=()):
            executed_sql.append(query)
            return await original_execute(query, params)

        monkeypatch.setattr(backend, "execute", recording_execute)
        # Exercise the same construction and initialization path used by a
        # running agent, rather than calling the migration helper directly.
        log_store = SignalLogStore(backend)
        await log_store.initialize()
        dispatcher_agent = _Agent(agent_a)
        registry = SourceRegistry()
        registry.register(_registration(dispatcher_agent))
        dispatcher = SignalDispatcher(
            agent=dispatcher_agent,
            registry=registry,
            lock_manager=OrderedLockManager(),
            store=log_store,
        )
        await dispatcher.initialize_durable_delivery()
        migrated = DurableSignalStore(backend)

        rows = await backend.fetch_all(
            "SELECT event_id, agent_id, source, source_sequence "
            "FROM durable_signal_events ORDER BY agent_id, source, event_id"
        )
        sequences = {(row[0], row[1], row[2]): int(row[3]) for row in rows}
        ordered_a_ids = sorted(item.event_id for item in agent_a_events)
        assert [sequences[(event_id, agent_a, source)] for event_id in ordered_a_ids] == [
            7,
            8,
            9,
        ]
        assert sequences[(agent_b_event.event_id, agent_b, source)] == 1
        assert sequences[(other_source_event.event_id, agent_a, other_source)] == 12

        assert (
            await dispatcher.capture_durable_source_boundary(source=source)
        ).sequence == 9
        assert (
            await dispatcher.capture_durable_source_boundary(source=other_source)
        ).sequence == 12
        assert (
            await migrated.capture_source_boundary(agent_id=agent_b, source=source)
        ).sequence == 1

        next_a = await dispatcher.dispatch_signal(
            _signal(agent_id=agent_a, message="post-migration"),
            source_event_id="post-migration:a",
        )
        assert next_a.status is Status.OK
        assert (
            await dispatcher.capture_durable_source_boundary(source=source)
        ).sequence == 10

        set_updates = [
            sql
            for sql in executed_sql
            if "WITH ranked_source_events AS" in sql
        ]
        assert len(set_updates) == 3  # one per scope, not one per legacy row
        assert all("ROW_NUMBER() OVER (ORDER BY event_id)" in sql for sql in set_updates)
    finally:
        if dispatcher is not None:
            await dispatcher.shutdown_durable_delivery()
        if dispatcher_agent is not None:
            await _close(backend, dispatcher_agent)
        else:
            await backend.close()


@pytest.mark.asyncio
async def test_completed_source_schema_fast_path_does_not_scan_history(
    tmp_path, monkeypatch
):
    """A normal boot uses schema metadata and never enters the backfill SQL."""

    backend = SQLiteBackend(str(tmp_path / "source-boundary-fast-path.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    try:
        await store.persist_signal(
            _signal(agent_id="did:agent:fast-path"),
            agent_id="did:agent:fast-path",
            source_event_id="fast-path:0",
            retention_days=7,
        )
        plan = await backend.fetch_all(
            "EXPLAIN QUERY PLAN "
            "SELECT source_sequence FROM durable_signal_events "
            "WHERE agent_id = ? AND source = ? "
            "AND source_sequence IS NOT NULL "
            "ORDER BY source_sequence DESC LIMIT 1",
            ("did:agent:fast-path", "provider.message"),
        )
        assert any(
            "idx_durable_signal_events_scope_sequence" in str(row[-1])
            for row in plan
        )
        observed_sql: list[str] = []
        originals = {
            name: getattr(backend, name)
            for name in ("execute", "fetch_one", "fetch_all", "fetch_val")
        }

        def recorder(name):
            async def record(query, params=()):
                observed_sql.append(query)
                return await originals[name](query, params)

            return record

        for name in originals:
            monkeypatch.setattr(backend, name, recorder(name))

        await DurableSignalStore(backend).initialize()
        normalized = "\n".join(" ".join(sql.split()) for sql in observed_sql)
        assert "SELECT DISTINCT agent_id, source" not in normalized
        assert "ROW_NUMBER() OVER" not in normalized
        assert "WHERE source_sequence IS NULL" not in normalized
        assert "ALTER TABLE durable_signal_events ADD COLUMN source_sequence" not in normalized
        assert "CREATE TRIGGER durable_signal_events_require" not in normalized
    finally:
        await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malformed_index_ddl",
    (
        "CREATE INDEX idx_durable_signal_events_scope_sequence "
        "ON durable_signal_events(target_agent)",
        "CREATE UNIQUE INDEX idx_durable_signal_events_scope_sequence "
        "ON durable_signal_events(agent_id, source_sequence, source)",
        "CREATE UNIQUE INDEX idx_durable_signal_events_scope_sequence "
        "ON durable_signal_events(agent_id, source, source_sequence, event_id)",
        "CREATE UNIQUE INDEX idx_durable_signal_events_scope_sequence "
        "ON durable_signal_events(lower(agent_id), source, source_sequence)",
        "CREATE UNIQUE INDEX idx_durable_signal_events_scope_sequence "
        "ON durable_signal_events(agent_id COLLATE NOCASE, source, source_sequence)",
        "CREATE UNIQUE INDEX idx_durable_signal_events_scope_sequence "
        "ON durable_signal_events(agent_id, source, source_sequence DESC)",
        "CREATE UNIQUE INDEX idx_durable_signal_events_scope_sequence "
        "ON durable_signal_events(agent_id, source, source_sequence) "
        "WHERE source_sequence > 0",
    ),
    ids=(
        "non-unique-wrong-column",
        "wrong-order",
        "extra-key",
        "expression-key",
        "wrong-collation",
        "descending-key",
        "partial",
    ),
)
async def test_sqlite_bootstrap_repairs_every_malformed_owned_index_shape(
    tmp_path, malformed_index_ddl
):
    """The owned name is proof only when both SQLite PRAGMAs are exact."""

    backend = SQLiteBackend(str(tmp_path / "malformed-source-index.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    try:
        await backend.execute(
            f"DROP INDEX {store.SOURCE_SEQUENCE_SCOPE_INDEX}"
        )
        await backend.execute(malformed_index_ddl)

        repaired = DurableSignalStore(backend)
        await repaired.initialize()
        catalog = await repaired._sqlite_source_sequence_index_catalog()
        assert repaired._sqlite_source_sequence_index_catalog_valid(catalog)

        first = await repaired.persist_signal(
            _signal(agent_id="did:agent:index-repair"),
            agent_id="did:agent:index-repair",
            source_event_id="index-repair:1",
            retention_days=7,
        )
        second = await repaired.persist_signal(
            _signal(agent_id="did:agent:index-repair"),
            agent_id="did:agent:index-repair",
            source_event_id="index-repair:2",
            retention_days=7,
        )
        with pytest.raises(QueryError, match="UNIQUE constraint failed"):
            await backend.execute(
                "UPDATE durable_signal_events SET source_sequence = ? "
                "WHERE event_id = ?",
                (first.source_sequence, second.event_id),
            )
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_sqlite_valid_source_sequence_index_is_preserved(tmp_path):
    """An exact index is a metadata-only fast path, not drop/recreate churn."""

    backend = SQLiteBackend(str(tmp_path / "valid-source-index.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    try:
        # Triggers occupy a separate SQLite namespace and may legally share
        # the index name. Catalog lookup must select the index row explicitly.
        await backend.execute(
            "CREATE TRIGGER idx_durable_signal_events_scope_sequence "
            "AFTER UPDATE OF urgency ON durable_signal_events "
            "BEGIN SELECT 1; END"
        )
        before = await backend.fetch_one(
            "SELECT rootpage, sql FROM sqlite_master "
            "WHERE type = 'index' AND name = ?",
            (store.SOURCE_SEQUENCE_SCOPE_INDEX,),
        )
        schema_version = await backend.fetch_val("PRAGMA schema_version")

        async with store._schema_bootstrap_transaction():
            await store._ensure_source_sequence_index()

        assert await backend.fetch_one(
            "SELECT rootpage, sql FROM sqlite_master "
            "WHERE type = 'index' AND name = ?",
            (store.SOURCE_SEQUENCE_SCOPE_INDEX,),
        ) == before
        assert await backend.fetch_val("PRAGMA schema_version") == schema_version
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_sqlite_malformed_index_repair_rolls_back_on_existing_duplicates(
    tmp_path,
):
    """A failed unique build restores the old index and is restart-safe."""

    backend = SQLiteBackend(str(tmp_path / "duplicate-source-index.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    try:
        first = await store.persist_signal(
            _signal(agent_id="did:agent:index-corruption"),
            agent_id="did:agent:index-corruption",
            source_event_id="index-corruption:1",
            retention_days=7,
        )
        second = await store.persist_signal(
            _signal(agent_id="did:agent:index-corruption"),
            agent_id="did:agent:index-corruption",
            source_event_id="index-corruption:2",
            retention_days=7,
        )
        await backend.execute(
            f"DROP INDEX {store.SOURCE_SEQUENCE_SCOPE_INDEX}"
        )
        malformed_ddl = (
            "CREATE INDEX idx_durable_signal_events_scope_sequence "
            "ON durable_signal_events(target_agent)"
        )
        await backend.execute(malformed_ddl)
        await backend.execute(
            "UPDATE durable_signal_events SET source_sequence = ? "
            "WHERE event_id = ?",
            (first.source_sequence, second.event_id),
        )

        with pytest.raises(TransactionError, match="UNIQUE constraint failed"):
            await DurableSignalStore(backend).initialize()

        assert await backend.fetch_val(
            "SELECT COUNT(*) FROM durable_signal_events "
            "WHERE agent_id = ? AND source = ? AND source_sequence = ?",
            (
                "did:agent:index-corruption",
                "provider.message",
                first.source_sequence,
            ),
        ) == 2
        assert await backend.fetch_val(
            "SELECT sql = ? FROM sqlite_master "
            "WHERE type = 'index' AND name = ?",
            (malformed_ddl, store.SOURCE_SEQUENCE_SCOPE_INDEX),
        ) == 1

        await backend.execute(
            "UPDATE durable_signal_events SET source_sequence = ? "
            "WHERE event_id = ?",
            (second.source_sequence, second.event_id),
        )
        restarted = DurableSignalStore(backend)
        await restarted.initialize()
        assert restarted._sqlite_source_sequence_index_catalog_valid(
            await restarted._sqlite_source_sequence_index_catalog()
        )
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_sqlite_malformed_index_repair_serializes_across_connections(tmp_path):
    """Two restarting processes converge one malformed index without a race."""

    path = tmp_path / "concurrent-source-index.db"
    first_backend = SQLiteBackend(str(path))
    second_backend = SQLiteBackend(str(path))
    await first_backend.connect()
    await second_backend.connect()
    first = DurableSignalStore(first_backend)
    second = DurableSignalStore(second_backend)
    try:
        await first.initialize()
        await first_backend.execute(
            f"DROP INDEX {first.SOURCE_SEQUENCE_SCOPE_INDEX}"
        )
        await first_backend.execute(
            "CREATE INDEX idx_durable_signal_events_scope_sequence "
            "ON durable_signal_events(target_agent)"
        )

        await asyncio.wait_for(
            asyncio.gather(first.initialize(), second.initialize()),
            timeout=10,
        )
        assert first._sqlite_source_sequence_index_catalog_valid(
            await first._sqlite_source_sequence_index_catalog()
        )

        schema_version = await first_backend.fetch_val("PRAGMA schema_version")
        await DurableSignalStore(second_backend).initialize()
        assert (
            await first_backend.fetch_val("PRAGMA schema_version")
            == schema_version
        )
    finally:
        await second_backend.close()
        await first_backend.close()


@pytest.mark.asyncio
async def test_empty_legacy_source_schema_completes_before_first_boundary(tmp_path):
    """An empty pre-#3006 ledger still installs a durable mixed-version fence."""

    backend = SQLiteBackend(str(tmp_path / "source-boundary-empty-migration.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    try:
        await _remove_sqlite_source_sequence_contract(backend)
        migrated = DurableSignalStore(backend)
        await migrated.initialize()
        state = await migrated._source_sequence_schema_state()
        assert state.column_exists and state.enforced and state.fence_exists
        assert (
            await migrated.capture_source_boundary(
                agent_id="did:agent:empty-migration", source="provider.message"
            )
        ).sequence == 0
        persisted = await migrated.persist_signal(
            _signal(agent_id="did:agent:empty-migration"),
            agent_id="did:agent:empty-migration",
            source_event_id="empty-migration:first",
            retention_days=7,
        )
        assert persisted.source_sequence == 1
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_sqlite_malformed_and_superseded_guard_family_is_replaced(tmp_path):
    """Trigger names alone cannot claim that a nullable migration completed."""

    backend = SQLiteBackend(str(tmp_path / "source-boundary-stale-guards.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:stale-guard"
    try:
        persisted = await store.persist_signal(
            _signal(agent_id=agent_id),
            agent_id=agent_id,
            source_event_id="stale-guard:legacy",
            retention_days=7,
        )
        await _remove_sqlite_source_sequence_contract(backend)
        await backend.execute(
            "ALTER TABLE durable_signal_events ADD COLUMN source_sequence BIGINT"
        )

        # Occupy both desired, fingerprinted names with definitions that do
        # not guard anything, and leave a superseded family member beside them.
        await backend.execute(
            f"""
            CREATE TRIGGER {DurableSignalStore.SOURCE_SEQUENCE_INSERT_GUARD}
            BEFORE INSERT ON durable_signal_events
            BEGIN SELECT 1; END
            """
        )
        await backend.execute(
            f"""
            CREATE TRIGGER {DurableSignalStore.SOURCE_SEQUENCE_UPDATE_GUARD}
            BEFORE UPDATE OF source_sequence ON durable_signal_events
            BEGIN SELECT 1; END
            """
        )
        stale_name = (
            DurableSignalStore.SOURCE_SEQUENCE_GUARD_PREFIX + "insert_deadbeef"
        )
        await backend.execute(
            f"""
            CREATE TRIGGER {stale_name}
            BEFORE INSERT ON durable_signal_events
            BEGIN SELECT 1; END
            """
        )

        before = await DurableSignalStore(backend)._source_sequence_schema_state()
        assert not before.column_not_null
        assert not before.enforced
        assert not before.fence_definition_valid

        # The malformed pair can admit a nonpositive value. Bootstrap must not
        # install the desired names and then mistake the existing bad history
        # for a completed migration; the entire shape repair rolls back.
        await backend.execute(
            "UPDATE durable_signal_events SET source_sequence = 0 "
            "WHERE event_id = ?",
            (persisted.event_id,),
        )
        with pytest.raises(TransactionError, match="out of range"):
            await DurableSignalStore(backend).initialize()
        rolled_back = await DurableSignalStore(
            backend
        )._sqlite_source_sequence_guard_family()
        assert stale_name in rolled_back

        await backend.execute(
            "UPDATE durable_signal_events SET source_sequence = NULL "
            "WHERE event_id = ?",
            (persisted.event_id,),
        )

        migrated = DurableSignalStore(backend)
        await migrated.initialize()
        state = await migrated._source_sequence_schema_state()
        assert state.enforced and state.fence_exists
        assert state.fence_definition_valid and state.fence_validated
        family = await migrated._sqlite_source_sequence_guard_family()
        assert set(family) == {
            DurableSignalStore.SOURCE_SEQUENCE_INSERT_GUARD,
            DurableSignalStore.SOURCE_SEQUENCE_UPDATE_GUARD,
        }
        assert await backend.fetch_val(
            "SELECT source_sequence FROM durable_signal_events WHERE event_id = ?",
            (persisted.event_id,),
        ) == 1

        with pytest.raises(QueryError, match="source sequence is required"):
            await backend.execute(
                "UPDATE durable_signal_events SET source_sequence = 0 "
                "WHERE event_id = ?",
                (persisted.event_id,),
            )
    finally:
        await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "family",
    ("event_guard", "counter_fence"),
)
async def test_sqlite_case_variant_malformed_owned_trigger_family_repairs_under_contention(
    tmp_path, family
):
    """SQLite's case-insensitive trigger namespace is discovered and replaced."""

    path = tmp_path / f"case-variant-{family}.db"
    first_backend = SQLiteBackend(str(path))
    second_backend = SQLiteBackend(str(path))
    await first_backend.connect()
    await second_backend.connect()
    store = DurableSignalStore(first_backend)
    await store.initialize()
    agent_id = f"did:agent:case-variant:{family}"
    source = "provider.message"
    try:
        persisted = await store.persist_signal(
            _signal(agent_id=agent_id),
            agent_id=agent_id,
            source_event_id=f"case-variant:{family}:seed",
            retention_days=7,
        )
        if family == "event_guard":
            prefix = store.SOURCE_SEQUENCE_GUARD_PREFIX
            definitions = store.SOURCE_SEQUENCE_GUARDS
            relation = store.EVENTS
            malformed_event = "BEFORE INSERT"
        else:
            prefix = store.SOURCE_SEQUENCE_COUNTER_FENCE_PREFIX
            definitions = store.SOURCE_SEQUENCE_COUNTER_FENCES
            relation = store.SOURCE_SEQUENCES
            malformed_event = "BEFORE INSERT"

        desired_name = definitions[0][0]
        case_variant = desired_name.upper()
        await first_backend.execute(
            f'DROP TRIGGER "{desired_name}"'
        )
        await first_backend.execute(
            f'CREATE TRIGGER "{case_variant}" {malformed_event} ON {relation} '
            "BEGIN SELECT 1; END"
        )

        discovered = await store._sqlite_trigger_family(prefix)
        assert case_variant in discovered
        await asyncio.wait_for(
            asyncio.gather(
                DurableSignalStore(first_backend).initialize(),
                DurableSignalStore(second_backend).initialize(),
            ),
            timeout=10,
        )

        repaired = await store._sqlite_trigger_family(prefix)
        assert set(repaired) == {name for name, _ddl in definitions}
        assert all(name == name.casefold() for name in repaired)

        if family == "event_guard":
            with pytest.raises(QueryError, match="source sequence is required"):
                await first_backend.execute(
                    "UPDATE durable_signal_events SET source_sequence = 0 "
                    "WHERE event_id = ?",
                    (persisted.event_id,),
                )
        else:
            await first_backend.execute(
                "DELETE FROM durable_signal_source_sequence_recovery "
                "WHERE agent_id = ? AND source = ?",
                (agent_id, source),
            )
            await first_backend.execute(
                "DELETE FROM durable_signal_source_sequence_high_water "
                "WHERE agent_id = ? AND source = ?",
                (agent_id, source),
            )
            with pytest.raises(QueryError, match="both exact counter copies"):
                await first_backend.execute(
                    "UPDATE durable_signal_source_sequences "
                    "SET current_sequence = current_sequence "
                    "WHERE agent_id = ? AND source = ?",
                    (agent_id, source),
                )

        schema_version = await first_backend.fetch_val("PRAGMA schema_version")
        await DurableSignalStore(second_backend).initialize()
        assert await first_backend.fetch_val("PRAGMA schema_version") == schema_version
    finally:
        await second_backend.close()
        await first_backend.close()


@pytest.mark.asyncio
async def test_source_sequence_repair_preserves_maximum_and_overflow(tmp_path):
    """Repair never lowers a counter and ingress cannot wrap signed BIGINT."""

    backend = SQLiteBackend(str(tmp_path / "source-boundary-overflow.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:source-overflow"
    source = "provider.message"
    try:
        persisted = await store.persist_signal(
            _signal(agent_id=agent_id),
            agent_id=agent_id,
            source_event_id="overflow:first",
            retention_days=7,
        )
        await backend.execute(
            "UPDATE durable_signal_events SET source_sequence = ? "
            "WHERE event_id = ?",
            ((1 << 63) - 1, persisted.event_id),
        )
        await backend.execute(
            "UPDATE durable_signal_source_sequences SET current_sequence = 0 "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        )

        assert (
            await store.capture_source_boundary(agent_id=agent_id, source=source)
        ).sequence == (1 << 63) - 1
        with pytest.raises(TransactionError, match="source sequence exhausted") as exc:
            await store.persist_signal(
                _signal(agent_id=agent_id, message="must-not-wrap"),
                agent_id=agent_id,
                source_event_id="overflow:second",
                retention_days=7,
            )
        assert isinstance(exc.value.__cause__, OverflowError)
        assert await backend.fetch_val(
            "SELECT COUNT(*) FROM durable_signal_events "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        ) == 1
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_sqlite_mixed_writer_mirrors_a_sequence_newer_than_retained_maximum(
    tmp_path,
):
    """The database mirror covers rolling writers and non-prefix retention."""

    backend = SQLiteBackend(str(tmp_path / "source-boundary-recovery-mirror.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:source-recovery-mirror"
    source = "provider.message"
    try:
        first = await store.persist_signal(
            _signal(agent_id=agent_id),
            agent_id=agent_id,
            source_event_id="recovery-mirror:first",
            retention_days=7,
        )
        second_event_id = "recovery-mirror-event-two"
        async with backend.transaction():
            # Model the pre-recovery implementation: it advances only the
            # primary counter, then inserts the event in the same transaction.
            await backend.execute(
                "UPDATE durable_signal_source_sequences "
                "SET current_sequence = 2 WHERE agent_id = ? AND source = ?",
                (agent_id, source),
            )
            await backend.execute(
                """
                INSERT INTO durable_signal_events (
                    event_id, source_event_id, agent_id, target_agent, source,
                    kind, mode, payload, session_id, caller_identity,
                    visibility, urgency, dedupe_key, causation_chain,
                    arrived_at, committed_at, retention_until, source_sequence
                )
                SELECT ?, ?, agent_id, target_agent, source, kind, mode,
                       payload, session_id, caller_identity, visibility,
                       urgency, dedupe_key, causation_chain, arrived_at,
                       committed_at, retention_until, 2
                FROM durable_signal_events WHERE event_id = ?
                """,
                (second_event_id, "recovery-mirror:second", first.event_id),
            )
        assert await backend.fetch_val(
            "SELECT recovery_sequence "
            "FROM durable_signal_source_sequence_recovery "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        ) == 2
        assert await backend.fetch_val(
            "SELECT COUNT(*) FROM durable_signal_source_sequence_seen "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        ) == 1

        # Purge only the newer event, making the retained maximum 1 while the
        # exact committed boundary is still 2.
        await backend.execute(
            "UPDATE durable_signal_events SET retention_until = ? "
            "WHERE event_id = ?",
            (
                store.to_timestamp_param(
                    datetime.now(timezone.utc) - timedelta(seconds=1)
                ),
                second_event_id,
            ),
        )
        assert len(await store.purge_expired(agent_id=agent_id)) == 1
        await backend.execute("DROP TABLE durable_signal_source_sequences")

        recovered = DurableSignalStore(backend)
        await recovered.initialize()
        assert (
            await recovered.capture_source_boundary(
                agent_id=agent_id, source=source
            )
        ).sequence == 2
        assert (
            await recovered.persist_signal(
                _signal(agent_id=agent_id, message="after recovery"),
                agent_id=agent_id,
                source_event_id="recovery-mirror:third",
                retention_days=7,
            )
        ).source_sequence == 3
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_positive_exact_counters_repair_missing_seen_before_history_loss(
    tmp_path,
):
    """The boundary fast path restores loss evidence even without counter drift."""

    backend = SQLiteBackend(str(tmp_path / "source-boundary-seen-repair.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:seen-repair"
    source = "provider.message"
    try:
        persisted = await store.persist_signal(
            _signal(agent_id=agent_id),
            agent_id=agent_id,
            source_event_id="seen-repair:first",
            retention_days=7,
        )
        await backend.execute(
            "DELETE FROM durable_signal_source_sequence_seen "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        )

        assert (
            await store.capture_source_boundary(agent_id=agent_id, source=source)
        ).sequence == 1
        assert await backend.fetch_val(
            "SELECT COUNT(*) FROM durable_signal_source_sequence_seen "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        ) == 1

        await backend.execute(
            "UPDATE durable_signal_events SET retention_until = ? "
            "WHERE event_id = ?",
            (
                store.to_timestamp_param(
                    datetime.now(timezone.utc) - timedelta(seconds=1)
                ),
                persisted.event_id,
            ),
        )
        assert len(await store.purge_expired(agent_id=agent_id)) == 1
        await backend.execute(
            "DELETE FROM durable_signal_source_sequences "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        )
        await backend.execute(
            "DELETE FROM durable_signal_source_sequence_recovery "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        )
        await backend.execute(
            "DELETE FROM durable_signal_source_sequence_high_water "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        )

        with pytest.raises(
            TransactionError,
            match="both exact counter copies were lost for a previously seen scope",
        ):
            await store.persist_signal(
                _signal(agent_id=agent_id, message="must-not-reuse-one"),
                agent_id=agent_id,
                source_event_id="seen-repair:second",
                retention_days=7,
            )
    finally:
        await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "purged_indices",
    ((0, 1, 2), (1,)),
    ids=("complete-retention-purge", "non-prefix-retention-purge"),
)
async def test_seen_scope_refuses_loss_of_both_exact_rows_after_any_retention_shape(
    tmp_path, purged_indices
):
    """Retained rows are never treated as exact after both counters disappear."""

    backend = SQLiteBackend(str(tmp_path / f"seen-loss-{len(purged_indices)}.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:seen-loss"
    source = "provider.message"
    try:
        persisted = [
            await store.persist_signal(
                _signal(agent_id=agent_id, message=f"seen-{index}"),
                agent_id=agent_id,
                source_event_id=f"seen-loss:{index}",
                retention_days=7,
            )
            for index in range(3)
        ]
        expired = store.to_timestamp_param(
            datetime.now(timezone.utc) - timedelta(seconds=1)
        )
        for index in purged_indices:
            await backend.execute(
                "UPDATE durable_signal_events SET retention_until = ? "
                "WHERE event_id = ?",
                (expired, persisted[index].event_id),
            )
        assert len(await store.purge_expired(agent_id=agent_id)) == len(purged_indices)

        await backend.execute(
            "DELETE FROM durable_signal_source_sequences "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        )
        await backend.execute(
            "DELETE FROM durable_signal_source_sequence_recovery "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        )
        await backend.execute(
            "DELETE FROM durable_signal_source_sequence_high_water "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        )
        assert await backend.fetch_val(
            "SELECT COUNT(*) FROM durable_signal_source_sequence_seen "
            "WHERE agent_id = ? AND source = ?",
            (agent_id, source),
        ) == 1

        with pytest.raises(
            TransactionError,
            match="both exact counter copies were lost for a previously seen scope",
        ):
            await store.capture_source_boundary(agent_id=agent_id, source=source)

        # The marker is scoped, not a singleton poison bit: an actually fresh
        # source in the same tenant still creates two zero rows and starts at 0.
        assert (
            await store.capture_source_boundary(
                agent_id=agent_id, source="provider.fresh"
            )
        ).sequence == 0
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_generic_durable_delivery_remains_unclaimed_until_release(tmp_path):
    """A held generic worker sees no lease and spends no retry attempt."""

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "held-generic-consumer.db", "did:agent:held-generic"
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-worker",
        source="provider.message",
        agent_id=agent.did,
    )
    snapshots = _HoldSnapshots(_held_state(agent.did))
    agent._hold_store = snapshots
    dispatcher.deactivate_durable_consumer = AsyncMock(
        side_effect=AssertionError("Hold must not deactivate a durable consumer")
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        result = await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did),
            source_event_id="provider:held-generic",
        )

        assert result.status is Status.DROPPED_QUIET_HOURS
        assert result.error == "hold_skipped"
        assert agent.action_calls == 0
        assert await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="workflow-executor",
        ) is None
        pending = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert len(pending) == 1
        assert pending[0].status == PENDING
        assert pending[0].attempts == 0
        dispatcher.deactivate_durable_consumer.assert_not_awaited()

        snapshots.snapshots[:] = [EffectiveHoldState(host=None, agent=None)]
        claimed = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="workflow-executor",
        )
        assert claimed is not None and claimed.status == LEASED
        assert claimed.attempts == 1
        assert await dispatcher.ack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id=claimed.delivery_id,
            lease_token=claimed.lease_token or "",
        )
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_hold_winning_during_public_claim_returns_attempt_neutral_lease(
    tmp_path,
):
    """The post-claim Hold fence atomically returns the unpublished token."""

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "held-public-claim-race.db", "did:agent:claim-race"
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-worker",
        source="provider.message",
        agent_id=agent.did,
        max_attempts=1,
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        accepted = await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did),
            source_event_id="provider:claim-race",
        )
        assert accepted.status is Status.OK
        agent._hold_store = _HoldSnapshots(
            EffectiveHoldState(host=None, agent=None),
            _held_state(agent.did),
        )

        assert await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="workflow-executor",
        ) is None
        deferred = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert deferred[0].status == RETRY
        assert deferred[0].attempts == 0
        assert deferred[0].last_error == "hold_deferred"

        agent._hold_store.snapshots[:] = [
            EffectiveHoldState(host=None, agent=None)
        ]
        claimed = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="workflow-executor",
        )
        assert claimed is not None and claimed.attempts == 1
        assert await dispatcher.ack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id=claimed.delivery_id,
            lease_token=claimed.lease_token or "",
        )
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("exact_event", (False, True), ids=("poll", "exact-event"))
async def test_hold_precheck_releases_volatile_initial_reservation(
    tmp_path,
    exact_event,
):
    """Held payload-elided work is made claimable without losing its sidecar."""

    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / f"held-initial-precheck-{exact_event}.db",
        f"did:agent:held-initial-precheck:{exact_event}",
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-worker",
        source="provider.message",
        agent_id=agent.did,
        max_attempts=1,
    )
    snapshots = _HoldSnapshots(EffectiveHoldState(host=None, agent=None))
    agent._hold_store = snapshots
    try:
        await dispatcher.register_durable_consumer(consumer)
        result = await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did),
            source_event_id=f"provider:held-initial:{exact_event}",
        )
        [activated] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        handoff = dispatcher._transient_durable_handoffs[activated.delivery_id]
        assert activated.status == LEASED
        assert activated.attempts == 0
        assert handoff.initial_lease_token is not None

        snapshots.snapshots[:] = [_held_state(agent.did)]
        if exact_event:
            claimed = await dispatcher.claim_durable_delivery_for_event(
                consumer_id=consumer.consumer_id,
                event_id=result.signal_id,
                executor_id="workflow-executor",
            )
        else:
            claimed = await dispatcher.claim_durable_delivery(
                consumer_id=consumer.consumer_id,
                executor_id="workflow-executor",
            )
        assert claimed is None
        [deferred] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert deferred.status == RETRY
        assert deferred.attempts == 0
        assert deferred.lease_owner is None
        assert deferred.lease_token is None
        assert handoff.initial_lease_token is None
        assert handoff.expires_at == handoff.retention_until

        snapshots.snapshots[:] = [EffectiveHoldState(host=None, agent=None)]
        resumed = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="workflow-executor",
        )
        assert resumed is not None and resumed.status == LEASED
        assert resumed.event.payload["message"] == "hello"
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("exact_event", (False, True), ids=("poll", "exact-event"))
async def test_hold_read_failure_after_claim_releases_exact_lease(
    tmp_path,
    exact_event,
):
    """A failed post-claim latch read cannot strand or spend a private lease."""

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / f"hold-read-fails-after-claim-{exact_event}.db",
        f"did:agent:hold-read-fails:{exact_event}",
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-worker",
        source="provider.message",
        agent_id=agent.did,
        max_attempts=1,
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        result = await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did),
            source_event_id=f"provider:hold-read-fails:{exact_event}",
        )
        hold_store = _FailingHoldRead(fail_on=2)
        agent._hold_store = hold_store

        with pytest.raises(HoldEnforcementUnavailableError) as caught:
            if exact_event:
                await dispatcher.claim_durable_delivery_for_event(
                    consumer_id=consumer.consumer_id,
                    event_id=result.signal_id,
                    executor_id="workflow-executor",
                )
            else:
                await dispatcher.claim_durable_delivery(
                    consumer_id=consumer.consumer_id,
                    executor_id="workflow-executor",
                )

        assert isinstance(caught.value.__cause__, RuntimeError)
        [deferred] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert hold_store.reads == 2
        assert deferred.status == RETRY
        assert deferred.attempts == 0
        assert deferred.lease_owner is None
        assert deferred.lease_token is None
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize('registered_before_refusal', [False, True])
async def test_failed_enqueue_callback_publication_joins_and_releases_original(tmp_path, registered_before_refusal):
    from kestrel_sovereign._async_ownership import await_owned_task
    from kestrel_sovereign.hold import HoldTurnRefusal
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / 'failed-enqueue-publication.db', 'did:agent:failed-enqueue-publication')
    consumer = DurableConsumerRegistration(consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source='channel.message', agent_id=agent.did,
        correlation_selector=f'payload.{DURABLE_COGNITION_MARKER}={DURABLE_COGNITION_MARKER_VALUE}', max_attempts=1)
    signal = _channel_signal(agent.did, 'publication-failure')
    rejected = RuntimeError('actual durable reservation callback publication refused')
    loop = asyncio.get_running_loop()
    factory = loop.get_task_factory()
    accepted = []
    class RejectRelease(asyncio.Task):
        def add_done_callback(self, callback, *, context=None):
            if getattr(callback, '__name__', '') == 'release_live_admission':
                if registered_before_refusal:
                    super().add_done_callback(callback, context=context)
                raise rejected
            return super().add_done_callback(callback, context=context)
    def rejecting_factory(loop, coro, **kwargs):
        task = RejectRelease(coro, loop=loop, **kwargs)
        accepted.append(task)
        return task
    async def defer(prompt):
        raise HoldTurnRefusal(agent_id=agent.did, effective_state=_held_state(agent.did))
    agent.process_input = defer
    try:
        await dispatcher.register_durable_consumer(consumer)
        loop.set_task_factory(rejecting_factory)
        try:
            with pytest.raises(BaseException) as caught:
                await dispatcher.enqueue_durable_cognition(signal,
                    source_event_id='telegram:update:publication-failure', consumer_id=consumer.consumer_id)
        finally:
            loop.set_task_factory(factory)
        original_dispatch = next(task for task in agent.tasks if task.get_name().startswith('durable_cognition:'))
        joined_before_manual_cleanup = original_dispatch.done()
        await await_owned_task(original_dispatch)
        await asyncio.sleep(0)
        assert joined_before_manual_cleanup, 'enqueue unwound without joining its accepted dispatch'
        from kestrel_sovereign.execution_custody import _explicit_control_chain
        assert any(error is rejected for error in _explicit_control_chain(caught.value))
        assert signal.id not in dispatcher._live_durable_cognition_event_ids
        [delivery] = await dispatcher.list_durable_deliveries(consumer_id=consumer.consumer_id)
        assert delivery.status == RETRY and delivery.attempts == 0
        async def resume(prompt):
            return 'genuine resumed turn after refused callback publication'
        agent.process_input = resume
        dispatcher._start_durable_cognition_drain(consumer.consumer_id)
        async with asyncio.timeout(_HANG_GUARD_SECONDS):
            while True:
                [delivery] = await dispatcher.list_durable_deliveries(consumer_id=consumer.consumer_id)
                if delivery.status == ACKNOWLEDGED:
                    break
                await asyncio.sleep(0.01)
        assert delivery.attempts == 1
    finally:
        loop.set_task_factory(factory)
        for task in accepted:
            await await_owned_task(task)
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_enqueue_publication_join_preserves_actual_caller_withdrawal(tmp_path):
    from kestrel_sovereign._async_ownership import create_owned_task, await_owned_task
    from kestrel_sovereign.execution_custody import _explicit_control_chain
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / 'cancelled-enqueue-publication.db', 'did:agent:cancelled-enqueue-publication')
    consumer = DurableConsumerRegistration(consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source='channel.message', agent_id=agent.did,
        correlation_selector=f'payload.{DURABLE_COGNITION_MARKER}={DURABLE_COGNITION_MARKER_VALUE}', max_attempts=1)
    entered, release = asyncio.Event(), asyncio.Event()
    async def actual_turn(prompt):
        entered.set()
        await release.wait()
        return 'genuine completed turn'
    agent.process_input = actual_turn
    rejected = RuntimeError('actual enqueue callback publication failure before caller withdrawal')
    loop = asyncio.get_running_loop()
    factory = loop.get_task_factory()
    class RejectRelease(asyncio.Task):
        def add_done_callback(self, callback, *, context=None):
            if getattr(callback, '__name__', '') == 'release_live_admission':
                raise rejected
            return super().add_done_callback(callback, context=context)
    caller = None
    try:
        await dispatcher.register_durable_consumer(consumer)
        loop.set_task_factory(lambda loop, coro, **kwargs: RejectRelease(coro, loop=loop, **kwargs))
        caller = create_owned_task(dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, 'caller-cancel'), source_event_id='telegram:update:caller-cancel',
            consumer_id=consumer.consumer_id))
        await asyncio.wait_for(entered.wait(), _HANG_GUARD_SECONDS)
        loop.set_task_factory(factory)
        caller.cancel('actual caller withdrawal during original join')
        await asyncio.sleep(0)
        assert not caller.done(), 'caller escaped its accepted actual turn'
        release.set()
        outcome = await await_owned_task(caller)
        assert outcome.error is not None and not isinstance(outcome.error, Exception), 'actual withdrawal was demoted to an ordinary exception'
        chain = tuple(_explicit_control_chain(outcome.error))
        assert any(error is rejected for error in chain)
        assert any(isinstance(error, asyncio.CancelledError) and error.args == ('actual caller withdrawal during original join',) for error in chain)
        assert all(task.done() for task in agent.tasks)
        assert not dispatcher._live_durable_cognition_event_ids
    finally:
        loop.set_task_factory(factory)
        release.set()
        if caller is not None:
            await await_owned_task(caller)
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['allocation', 'publication_before', 'publication_after'])
async def test_unstarted_durable_enqueue_refusal_releases_original_reservation(tmp_path, failure):
    from kestrel_sovereign._async_ownership import await_owned_task
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / 'unstarted-enqueue.db', 'did:agent:unstarted-enqueue')
    signal = _channel_signal(agent.did, 'unstarted-enqueue')
    rejected = RuntimeError('actual original durable dispatch admission refused')
    loop = asyncio.get_running_loop()
    factory = loop.get_task_factory()
    accepted = []
    class RejectStart(asyncio.Task):
        def add_done_callback(self, callback, *, context=None):
            if getattr(callback, '__name__', '') == 'close_unstarted':
                if failure == 'publication_after':
                    super().add_done_callback(callback, context=context)
                raise rejected
            return super().add_done_callback(callback, context=context)
    def rejecting_factory(loop, coro, **kwargs):
        if failure == 'allocation':
            raise rejected
        task = RejectStart(coro, loop=loop, **kwargs)
        accepted.append(task)
        return task
    try:
        loop.set_task_factory(rejecting_factory)
        try:
            with pytest.raises(BaseException) as caught:
                await dispatcher.enqueue_durable_cognition(signal,
                    source_event_id='telegram:update:unstarted', consumer_id=DURABLE_COGNITION_CONSUMER_ID)
        finally:
            loop.set_task_factory(factory)
        from kestrel_sovereign.execution_custody import _explicit_control_chain
        assert any(error is rejected for error in _explicit_control_chain(caught.value))
        assert all(task.done() for task in accepted), 'unstarted accepted owner was abandoned'
        assert signal.id not in dispatcher._live_durable_cognition_event_ids
        assert await backend.fetch_val('SELECT COUNT(*) FROM durable_signal_events') == 0
    finally:
        loop.set_task_factory(factory)
        for task in accepted:
            await await_owned_task(task)
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_mutable_enqueued_id_releases_original_first_claim_fence(tmp_path):
    from kestrel_sdk.signals import Visibility
    from kestrel_sovereign.hold import HoldTurnRefusal
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / 'mutable-enqueue-identity.db', 'did:agent:mutable-enqueue')
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID, source='channel.message', agent_id=agent.did,
        correlation_selector=f'payload.{DURABLE_COGNITION_MARKER}={DURABLE_COGNITION_MARKER_VALUE}',
        max_attempts=1)
    signal = replace(_channel_signal(agent.did, 'mutable-id'), visibility=Visibility.USER_VISIBLE)
    original_id = signal.id
    emitted = []
    async def emit(kind, payload):
        if kind == 'signal_completed':
            emitted.append(True)
            signal.id = 'public-id-changed-after-terminal-emission'
    agent.emit_event = emit
    async def defer(prompt):
        raise HoldTurnRefusal(agent_id=agent.did, effective_state=_held_state(agent.did))
    agent.process_input = defer
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(signal,
            source_event_id='telegram:update:mutable-id', consumer_id=consumer.consumer_id)
        result = await asyncio.wait_for(handle.wait(), _HANG_GUARD_SECONDS)
        await asyncio.sleep(0)
        [delivery] = await dispatcher.list_durable_deliveries(consumer_id=consumer.consumer_id)
        assert result.status is Status.COALESCED and emitted
        assert delivery.status == RETRY and delivery.attempts == 0
        assert original_id not in dispatcher._live_durable_cognition_event_ids, 'completed enqueue stranded its original live-event reservation'
        async def resume(prompt):
            return 'genuine resumed turn'
        agent.process_input = resume
        dispatcher._start_durable_cognition_drain(consumer.consumer_id)
        async with asyncio.timeout(_HANG_GUARD_SECONDS):
            while True:
                [delivery] = await dispatcher.list_durable_deliveries(consumer_id=consumer.consumer_id)
                if delivery.status == ACKNOWLEDGED:
                    break
                await asyncio.sleep(0.01)
        assert delivery.attempts == 1
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_late_hold_refusal_preserves_durable_retry_budget(tmp_path):
    """The universal turn gate returns its exact lease without an attempt."""

    from kestrel_sovereign.hold import HoldTurnRefusal

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "held-late-refusal-budget.db",
        "did:agent:held-late-refusal",
        rate_limit=RateLimit(per_minute=1, per_hour=1, burst=1),
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=1,
    )
    held_state = _held_state(agent.did)
    agent._hold_store = _HoldSnapshots(EffectiveHoldState(host=None, agent=None))
    agent.process_input = AsyncMock(
        side_effect=HoldTurnRefusal(
            agent_id=agent.did,
            effective_state=held_state,
        )
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "late-hold"),
            source_event_id="telegram:update:late-hold",
            consumer_id=consumer.consumer_id,
        )

        result = await asyncio.wait_for(handle.wait(), timeout=1.0)
        [delivery] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert result.status is Status.COALESCED
        assert result.error == "hold_deferred"
        assert delivery.status == RETRY
        assert delivery.attempts == 0

        agent.process_input = AsyncMock(return_value="resumed")
        dispatcher._start_durable_cognition_drain(consumer.consumer_id)
        for _ in range(100):
            [delivery] = await dispatcher.list_durable_deliveries(
                consumer_id=consumer.consumer_id
            )
            if delivery.status == ACKNOWLEDGED:
                break
            await asyncio.sleep(0.01)
        assert delivery.status == ACKNOWLEDGED
        assert delivery.attempts == 1
        agent.process_input.assert_awaited_once()
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_drain_requested_mid_scan_is_not_lost(tmp_path):
    """A wake that lands while a drainer scans a stale snapshot still drains.

    The owner heartbeat requeues a dead runtime's lease and asks for a drain.
    If the running drainer read its candidates before that commit, dropping
    the request left the recovered row in ``retry`` until an unrelated event
    arrived (the CI flake in ``test_crash_mid_submission_turn_...``).
    """

    from kestrel_sovereign.hold import HoldTurnRefusal

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "drain-rerun.db",
        "did:agent:drain-rerun",
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    agent._hold_store = _HoldSnapshots(EffectiveHoldState(host=None, agent=None))
    agent.process_input = AsyncMock(
        side_effect=HoldTurnRefusal(
            agent_id=agent.did,
            effective_state=_held_state(agent.did),
        )
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "drain-rerun"),
            source_event_id="telegram:update:drain-rerun",
            consumer_id=consumer.consumer_id,
        )
        await asyncio.wait_for(handle.wait(), timeout=1.0)
        [delivery] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert delivery.status == RETRY
        agent.process_input = AsyncMock(return_value="resumed")

        # Both reads of the first drain return the snapshot from before the
        # row became retryable; the second blocks until the wake has landed.
        real_list = dispatcher.list_durable_deliveries
        stale_reads = 0
        in_second_read = asyncio.Event()
        release = asyncio.Event()

        async def stale_list(*args, **kwargs):
            nonlocal stale_reads
            if stale_reads < 2:
                stale_reads += 1
                if stale_reads == 2:
                    in_second_read.set()
                    await release.wait()
                return []
            return await real_list(*args, **kwargs)

        dispatcher.list_durable_deliveries = stale_list
        dispatcher._start_durable_cognition_drain(consumer.consumer_id)
        await asyncio.wait_for(in_second_read.wait(), timeout=1.0)
        # The recovery wake arrives while that drainer is still running.
        dispatcher._start_durable_cognition_drain(consumer.consumer_id)
        release.set()

        for _ in range(200):
            [delivery] = await real_list(consumer_id=consumer.consumer_id)
            if delivery.status == ACKNOWLEDGED:
                break
            await asyncio.sleep(0.01)
        assert delivery.status == ACKNOWLEDGED
        agent.process_input.assert_awaited_once()
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("exact_event", [False, True])
async def test_public_claim_failed_hold_rollback_is_recovered_attempt_neutral(
    tmp_path,
    exact_event,
):
    """A crashed public claimant cannot spend max_attempts before publication."""

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / f"public-hold-rollback-{exact_event}.db",
        f"did:agent:public-hold-rollback:{exact_event}",
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow.public-consumer",
        source="provider.message",
        agent_id=agent.did,
        max_attempts=1,
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        accepted = await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did),
            source_event_id=f"provider:public-hold-rollback:{exact_event}",
        )
        agent._hold_store = _HoldSnapshots(
            EffectiveHoldState(host=None, agent=None),
            _held_state(agent.did),
        )
        original_release = dispatcher._release_durable_delivery_for_hold
        dispatcher._release_durable_delivery_for_hold = AsyncMock(
            side_effect=RuntimeError("rollback database unavailable")
        )
        try:
            with pytest.raises(RuntimeError, match="rollback database unavailable"):
                if exact_event:
                    await dispatcher.claim_durable_delivery_for_event(
                        consumer_id=consumer.consumer_id,
                        event_id=accepted.signal_id,
                        executor_id="workflow-executor",
                    )
                else:
                    await dispatcher.claim_durable_delivery(
                        consumer_id=consumer.consumer_id,
                        executor_id="workflow-executor",
                    )
        finally:
            dispatcher._release_durable_delivery_for_hold = original_release

        [unpublished] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert unpublished.status == LEASED
        assert unpublished.attempts == 1
        assert unpublished.last_error == "cognition admission pending"

        await backend.execute(
            "UPDATE durable_signal_deliveries SET lease_expires_at = ? "
            "WHERE delivery_id = ?",
            (
                dispatcher._durable_store.to_timestamp_param(
                    datetime.now(timezone.utc) - timedelta(seconds=1)
                ),
                unpublished.delivery_id,
            ),
        )
        agent._hold_store = _HoldSnapshots(EffectiveHoldState(host=None, agent=None))
        resumed = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="replacement-executor",
        )

        assert resumed is not None
        assert resumed.attempts == 1
        assert resumed.last_error is None
        [published] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert published.status == LEASED
        assert published.attempts == 1
        assert published.last_error is None
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


async def _held_cognition_restart_scenario(tmp_path, *, stall=None) -> None:
    """Hold work across a restart, release it, and see it run exactly once.

    Each wait starts with ``stall`` queued on the loop, if one is given, so a
    test can move the loop clock while the awaited work is in flight. The
    waits are bounded on a thread, and the drain passes are awaited rather
    than slept past or polled for, so nothing here reads the loop clock
    (#3858: a 1s ``wait_for`` on the first admission timed out on CI).
    """

    async def settled(awaitable, *, step):
        if stall is not None:
            asyncio.get_running_loop().call_soon(stall)
        return await await_within_hang_guard(awaitable, step=step)

    path = tmp_path / "held-cognition-restart.db"
    did = "did:agent:held-restart"
    backend_a, agent_a, dispatcher_a = await _channel_dispatcher(path, did)
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=1,
    )
    agent_a._hold_store = _HoldSnapshots(_held_state(did))
    agent_a.process_input = AsyncMock(return_value="must not run")
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        handle = await dispatcher_a.enqueue_durable_cognition(
            _channel_signal(did, "held-across-restart"),
            source_event_id="telegram:update:held-across-restart",
            consumer_id=consumer.consumer_id,
        )
        admission = await settled(
            handle.wait_for_durable_admission(),
            step="the held signal's durable admission",
        )
        result = await settled(handle.wait(), step="the held signal's result")
        delivery = await dispatcher_a.get_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=handle.signal_id,
        )
        assert admission.disposition is DurableAdmissionDisposition.HELD
        assert admission.acknowledged is False
        assert result.status is Status.COALESCED
        assert result.error == "hold_deferred"
        assert delivery is not None and delivery.status == PENDING
        assert delivery.attempts == 0
        agent_a.process_input.assert_not_awaited()
    finally:
        await dispatcher_a.shutdown_durable_delivery()
        await _close(backend_a, agent_a)

    backend_b, agent_b, dispatcher_b = await _channel_dispatcher(path, did)
    snapshots = _HoldSnapshots(_held_state(did))
    agent_b._hold_store = snapshots
    agent_b.process_input = AsyncMock(return_value="ok")
    try:
        await dispatcher_b.register_durable_consumer(consumer)
        await dispatcher_b.start_durable_cognition_consumer(consumer.consumer_id)
        held_pass = dispatcher_b._durable_cognition_drainers.get(consumer.consumer_id)
        if held_pass is not None:
            await settled(held_pass, step="the drain's pass under Hold")
        held_delivery = await dispatcher_b.get_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=handle.signal_id,
        )
        assert held_delivery is not None and held_delivery.status == PENDING
        assert held_delivery.attempts == 0
        agent_b.process_input.assert_not_awaited()

        snapshots.snapshots[:] = [EffectiveHoldState(host=None, agent=None)]
        dispatcher_b._start_durable_cognition_drain(consumer.consumer_id)
        released_pass = dispatcher_b._durable_cognition_drainers[consumer.consumer_id]
        await settled(released_pass, step="the drain's pass after Release")
        delivery = await dispatcher_b.get_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=handle.signal_id,
        )
        assert delivery is not None and delivery.status == ACKNOWLEDGED
        assert delivery.attempts == 1
        agent_b.process_input.assert_awaited_once()

        duplicate = await dispatcher_b.enqueue_durable_cognition(
            _channel_signal(did, "held-across-restart"),
            source_event_id="telegram:update:held-across-restart",
            consumer_id=consumer.consumer_id,
        )
        duplicate_admission = await settled(
            duplicate.wait_for_durable_admission(),
            step="the duplicate's durable admission",
        )
        duplicate_result = await settled(
            duplicate.wait(), step="the duplicate's result"
        )
        assert duplicate_admission.disposition is DurableAdmissionDisposition.DUPLICATE
        assert duplicate_result.status is Status.COALESCED
        agent_b.process_input.assert_awaited_once()
    finally:
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_held_durable_cognition_survives_restart_and_runs_once_after_release(
    tmp_path,
):
    """A restart preserves deferred channel work without terminal duplication."""

    await _held_cognition_restart_scenario(tmp_path)


@pytest.mark.asyncio
async def test_held_cognition_restart_does_not_depend_on_the_loop_clock(tmp_path):
    """The restart scenario holds however far the loop clock runs (#3858).

    An hour of loop time passes inside every wait, including the first
    admission's, which a 1s loop-clock ``wait_for`` once timed out on CI, and
    the work still runs exactly once, after Release.
    """

    with advanceable_loop_clock() as clock:
        await _held_cognition_restart_scenario(
            tmp_path, stall=lambda: clock.advance(3600.0)
        )


def _native_a2a_snapshot(task, recipient_id, lifecycle_revision=0):
    from kestrel_sovereign.a2a.stores.unified.context_store import ContextOwnership
    from kestrel_sovereign.a2a.stores.unified.task_store import NativeTaskSnapshot
    return NativeTaskSnapshot(
        task=task, lifecycle_revision=lifecycle_revision,
        ownership=ContextOwnership(task.context_id, "", recipient_id, "did:peer:creator"),
    )


@pytest.mark.asyncio
async def test_held_a2a_submission_wake_survives_restart_without_peer_reemit(
    tmp_path,
):
    """The one-shot task callback leaves a restart-drainable cognition row."""

    from kestrel_sovereign.signals.sources.a2a_task_submitted import (
        DURABLE_COGNITION_CONSUMER_ID as A2A_CONSUMER,
    )
    from kestrel_sovereign.signals.sources.a2a_task_submitted import (
        build_signal_for_submitted_task,
    )

    path = tmp_path / "held-a2a-restart.db"
    did = "did:agent:held-a2a-restart"
    from kestrel_sdk.native_a2a.types import Task, TaskState, TaskStatus
    task = Task(
        id="task-held-across-restart",
        context_id="context-held-across-restart",
        status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
    )
    consumer = DurableConsumerRegistration(
        consumer_id=A2A_CONSUMER,
        source="a2a.task_submitted",
        agent_id=did,
        max_attempts=0,
    )

    backend_a, agent_a, dispatcher_a = await _a2a_submitted_dispatcher(path, did)
    agent_a._hold_store = _HoldSnapshots(_held_state(did))
    agent_a.process_input = AsyncMock(return_value="must not run")
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        handle = await dispatcher_a.enqueue_durable_cognition(
            build_signal_for_submitted_task(_native_a2a_snapshot(task, did), target_agent=did),
            source_event_id=submitted_input_identity(task.id, 0),
            consumer_id=A2A_CONSUMER,
        )
        assert (
            await handle.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.HELD
        assert (await handle.wait()).error == "hold_deferred"
        [delivery] = await dispatcher_a.list_durable_deliveries(
            consumer_id=A2A_CONSUMER
        )
        assert delivery.status == PENDING
        assert delivery.attempts == 0
        agent_a.process_input.assert_not_awaited()
    finally:
        await dispatcher_a.shutdown_durable_delivery()
        await _close(backend_a, agent_a)

    backend_b, agent_b, dispatcher_b = await _a2a_submitted_dispatcher(path, did)
    snapshots = _HoldSnapshots(_held_state(did))
    agent_b._hold_store = snapshots
    agent_b.process_input = AsyncMock(return_value="resumed")
    try:
        await dispatcher_b.register_durable_consumer(consumer)
        await dispatcher_b.start_durable_cognition_consumer(A2A_CONSUMER)
        await asyncio.sleep(0.05)
        agent_b.process_input.assert_not_awaited()

        snapshots.snapshots[:] = [EffectiveHoldState(host=None, agent=None)]
        for _ in range(150):
            [delivery] = await dispatcher_b.list_durable_deliveries(
                consumer_id=A2A_CONSUMER
            )
            if delivery.status == ACKNOWLEDGED:
                break
            await asyncio.sleep(0.01)

        assert delivery.status == ACKNOWLEDGED
        assert delivery.attempts == 1
        agent_b.process_input.assert_awaited_once()
    finally:
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_privacy_elided_a2a_wake_rehydrates_after_restart_without_peer_reemit(
    tmp_path,
):
    """The A2A task ledger reconstructs a marker-only durable signal."""

    from types import MethodType

    from kestrel_sdk.native_a2a.types import Task, TaskState, TaskStatus

    from kestrel_sovereign.agent.event_manager import EventManagerMixin
    from kestrel_sovereign.privacy import get_privacy_preset
    from kestrel_sovereign.signals.sources.a2a_task_submitted import (
        DURABLE_COGNITION_CONSUMER_ID as A2A_CONSUMER,
    )
    from kestrel_sovereign.signals.sources.a2a_task_submitted import (
        build_signal_for_submitted_task,
    )

    path = tmp_path / "private-held-a2a-restart.db"
    did = "did:agent:private-held-a2a-restart"
    task = Task(
        id="private-task-held-across-restart", context_id="private-context",
        status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
    )
    consumer = DurableConsumerRegistration(
        consumer_id=A2A_CONSUMER,
        source="a2a.task_submitted",
        agent_id=did,
        max_attempts=0,
    )

    backend_a, agent_a, dispatcher_a = await _a2a_submitted_dispatcher(path, did)
    agent_a.privacy_config = get_privacy_preset("ephemeral")
    agent_a._hold_store = _HoldSnapshots(_held_state(did))
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        handle = await dispatcher_a.enqueue_durable_cognition(
            build_signal_for_submitted_task(_native_a2a_snapshot(task, did), target_agent=did),
            source_event_id=submitted_input_identity(task.id, 0),
            consumer_id=A2A_CONSUMER,
        )
        assert (
            await handle.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.HELD
        assert (await handle.wait()).error == "hold_deferred"
    finally:
        await dispatcher_a.shutdown_durable_delivery()
        await _close(backend_a, agent_a)

    backend_b, agent_b, dispatcher_b = await _a2a_submitted_dispatcher(path, did)
    agent_b.privacy_config = get_privacy_preset("ephemeral")
    agent_b._hold_store = _HoldSnapshots(EffectiveHoldState(host=None, agent=None))
    agent_b.process_input = AsyncMock(return_value="rehydrated")
    agent_b.task_manager = SimpleNamespace(
        get_task_snapshot=AsyncMock(return_value=_native_a2a_snapshot(task, did)),
    )
    agent_b.rehydrate_durable_cognition_signal = MethodType(
        EventManagerMixin.rehydrate_durable_cognition_signal,
        agent_b,
    )
    agent_b.durable_rehydratable_sources = (
        EventManagerMixin.durable_rehydratable_sources
    )
    try:
        await dispatcher_b.register_durable_consumer(consumer)
        await dispatcher_b.start_durable_cognition_consumer(A2A_CONSUMER)
        for _ in range(150):
            [delivery] = await dispatcher_b.list_durable_deliveries(
                consumer_id=A2A_CONSUMER
            )
            if delivery.status == ACKNOWLEDGED:
                break
            await asyncio.sleep(0.01)

        assert delivery.status == ACKNOWLEDGED
        agent_b.process_input.assert_awaited_once()
        assert task.id in agent_b.process_input.await_args.args[0]
        agent_b.task_manager.get_task_snapshot.assert_awaited_once_with(
            task.id,
            recipient_agent_id=did,
        )
    finally:
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_source_event_dedup_prevents_duplicate_delivery_and_side_effect(tmp_path):
    backend, agent, dispatcher = await _dispatcher(tmp_path / "dedup.db", "did:agent:one")
    await dispatcher.register_durable_consumer(
        DurableConsumerRegistration(
            consumer_id="all-messages", source="provider.message", agent_id=agent.did
        )
    )

    first = await dispatcher.dispatch_signal(
        _signal(agent_id=agent.did), source_event_id="provider-evt-1"
    )
    duplicate = await dispatcher.dispatch_signal(
        _signal(agent_id=agent.did, message="duplicate"), source_event_id="provider-evt-1"
    )

    assert first.status is Status.OK
    assert duplicate.status is Status.COALESCED
    assert agent.action_calls == 1
    deliveries = await dispatcher.list_durable_deliveries()
    assert len(deliveries) == 1
    assert deliveries[0].event.event_id == first.signal_id
    assert deliveries[0].source_sequence == 1
    assert (
        await dispatcher.capture_durable_source_boundary(source="provider.message")
    ).sequence == 1
    await _close(backend, agent)


@pytest.mark.asyncio
async def test_cursor_owned_cognition_rate_limit_keeps_durable_retry_after_admission(tmp_path):
    """A rate limit cannot turn committed Telegram work into a duplicate loss."""
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "cursor-rate-limit.db",
        "did:agent:one",
        rate_limit=RateLimit(per_minute=1, per_hour=300),
    )
    consumer = DurableConsumerRegistration(
        consumer_id="core.channel-cognition-v1",
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    try:
        await dispatcher.register_durable_consumer(consumer)

        first = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "first"),
            source_event_id="telegram:update:first",
            consumer_id=consumer.consumer_id,
        )
        assert (
            await first.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        assert (await first.wait()).status is Status.OK

        limited = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "limited"),
            source_event_id="telegram:update:limited",
            consumer_id=consumer.consumer_id,
        )
        assert (
            await limited.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        assert (await limited.wait()).status is Status.DROPPED_RATE_LIMIT
        limited_delivery = next(
            delivery
            for delivery in await dispatcher.list_durable_deliveries(
                consumer_id=consumer.consumer_id
            )
            if delivery.event.source_event_id == "telegram:update:limited"
        )
        assert limited_delivery.status == RETRY
        assert limited_delivery.max_attempts == 0

        # Reset test-only policy windows rather than sleeping, then drive the
        # retained delivery again. The provider had already received a durable
        # admission receipt; this duplicate only wakes the durable executor.
        dispatcher._rate.reset()
        dispatcher._coalescing.reset()
        retried = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "limited"),
            source_event_id="telegram:update:limited",
            consumer_id=consumer.consumer_id,
        )
        assert (
            await retried.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.DUPLICATE
        assert (await retried.wait()).status is Status.OK
        completed = next(
            delivery
            for delivery in await dispatcher.list_durable_deliveries(
                consumer_id=consumer.consumer_id
            )
            if delivery.event.source_event_id == "telegram:update:limited"
        )
        assert completed.status == ACKNOWLEDGED
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_cursor_owned_admission_resolves_before_a_hung_cognition_turn(tmp_path):
    """A Telegram cursor ACK never waits for the full durable cognition turn."""

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "cursor-immediate-admission.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    cognition_started = asyncio.Event()
    release_cognition = asyncio.Event()

    async def hung_cognition(_prompt: str):
        cognition_started.set()
        await release_cognition.wait()
        return "eventually processed"

    agent.process_input = hung_cognition
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "hung-turn"),
            source_event_id="telegram:update:hung-turn",
            consumer_id=consumer.consumer_id,
        )

        receipt = await asyncio.wait_for(handle.wait_for_durable_admission(), timeout=0.1)
        assert receipt.disposition is DurableAdmissionDisposition.COMMITTED
        await asyncio.wait_for(cognition_started.wait(), timeout=1)
        assert handle.task.done() is False
        delivery = (await dispatcher.list_durable_deliveries())[0]
        assert delivery.status == LEASED

        release_cognition.set()
        assert (await handle.wait()).status is Status.OK
        delivery = (await dispatcher.list_durable_deliveries())[0]
        assert delivery.status == ACKNOWLEDGED
    finally:
        release_cognition.set()
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_readmitting_a_terminally_failed_delivery_reports_delivery_failed(
    tmp_path,
):
    """Re-admission cannot revive a failed delivery, and says so (#3163).

    Reported as NOT_ADMITTED, it sent every producer that retries until
    admitted into a loop no retry could end: the A2A wake retried at its cap
    forever and boot reconciliation refused every restart.
    """

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "readmit-failed.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=1,
    )
    agent.process_input = AsyncMock(side_effect=RuntimeError("model route down"))
    try:
        await dispatcher.register_durable_consumer(consumer)
        first = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "exhausted"),
            source_event_id="telegram:update:exhausted",
            consumer_id=consumer.consumer_id,
        )
        assert (
            await first.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        await first.wait()
        [exhausted] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert exhausted.status == FAILED
        assert exhausted.attempts == 1

        dispatcher._rate.reset()
        dispatcher._coalescing.reset()
        again = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "exhausted"),
            source_event_id="telegram:update:exhausted",
            consumer_id=consumer.consumer_id,
        )
        receipt = await again.wait_for_durable_admission()
        result = await again.wait()

        assert receipt.disposition is DurableAdmissionDisposition.DELIVERY_FAILED
        # Still not an ACK: an external cursor stays where it was.
        assert receipt.acknowledged is False
        assert result.status is Status.FAILED
        assert "already failed terminally" in (result.error or "")
        agent.process_input.assert_awaited_once()
        [unchanged] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert unchanged.status == FAILED
        assert unchanged.attempts == 1
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_delivery_lookup_by_source_event_uses_the_admission_key(tmp_path):
    """Found by exactly the key admission deduplicates on, and nothing else."""

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "source-event-lookup.db", "did:agent:source-event-lookup"
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-worker",
        source="provider.message",
        agent_id=agent.did,
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did),
            source_event_id="provider:lookup",
        )

        async def lookup(**overrides):
            key = {
                "consumer_id": consumer.consumer_id,
                "source": "provider.message",
                "source_event_id": " provider:lookup ",
                **overrides,
            }
            return await dispatcher.get_durable_delivery_for_source_event(**key)

        found = await lookup()
        assert found is not None
        assert found.event.source_event_id == "provider:lookup"
        assert found.is_terminal is False
        assert await lookup(source="other.source") is None
        assert await lookup(consumer_id="other-consumer") is None
        assert await lookup(source_event_id="provider:other") is None

        claimed = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="workflow-executor",
        )
        assert claimed is not None
        assert await dispatcher.ack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id=claimed.delivery_id,
            lease_token=claimed.lease_token or "",
        )
        assert (await lookup()).is_terminal is True
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


class _ReconcilingA2AAgent(_Agent):
    """A booting agent running the real A2A outbox reconcile over one task."""

    from kestrel_sovereign.agent.event_manager import EventManagerMixin as _Mixin

    reconcile_a2a_cognition_wakes = _Mixin.reconcile_a2a_cognition_wakes

    def __init__(self, did: str, task, lifecycle_revision: int):
        from kestrel_sovereign.signals.sources.a2a import (
            build_a2a_task_complete_registration,
        )
        from kestrel_sovereign.signals.sources.a2a_task_submitted import (
            build_a2a_task_submitted_registration,
        )

        super().__init__(did)
        self.task = task
        self.prompts: list[str] = []
        self.hang = asyncio.Event()
        self.hang_turns = False
        self.signal_registry = SourceRegistry()
        self.signal_registry.register(build_a2a_task_submitted_registration())
        self.signal_registry.register(build_a2a_task_complete_registration())
        self.task_manager = SimpleNamespace(
            list_cognition_wake_candidates=AsyncMock(
                return_value=[
                    _native_a2a_snapshot(task, did, lifecycle_revision)
                ]
            )
        )

    async def process_input(self, prompt: str):
        self.prompts.append(prompt)
        if self.hang_turns:
            await self.hang.wait()
        return "handled"

    async def validate_cognition_signal_execution(self, signal):
        # EventManagerMixin's rule: a submission wake runs while the task is live.
        from kestrel_sdk.native_a2a.types import TaskState
        state = self.task.status.state
        return None if state in {TaskState.TASK_STATE_SUBMITTED, TaskState.TASK_STATE_WORKING} else f"task is {state}"


async def _reconciling_a2a_dispatcher(path, did: str, task, lifecycle_revision: int):
    backend = SQLiteBackend(str(path))
    await backend.connect()
    store = SignalLogStore(backend)
    await store.initialize()
    agent = _ReconcilingA2AAgent(did, task, lifecycle_revision)
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=agent.signal_registry,
        lock_manager=OrderedLockManager(),
        store=store,
    )
    agent.dispatcher = dispatcher
    await dispatcher.initialize_durable_delivery()
    return backend, agent, dispatcher


@pytest.mark.asyncio
async def test_crash_mid_submission_turn_recovers_one_wake_not_two(tmp_path):
    """A turn that set its task WORKING and then died resumes once (#3163).

    The live submission wake retries that work itself. Minting the WORKING
    identity beside it ran the same peer task twice at recovery.
    """

    from kestrel_sdk.native_a2a.types import Task, TaskState, TaskStatus

    from kestrel_sovereign.signals.sources.a2a_task_submitted import (
        DURABLE_COGNITION_CONSUMER_ID as SUBMITTED_CONSUMER,
    )
    from kestrel_sovereign.signals.sources.a2a_task_submitted import (
        build_signal_for_submitted_task,
    )

    path = tmp_path / "crash-mid-submission.db"
    did = "did:agent:crash-mid-submission"
    submitted = Task(
        id="peer-task", context_id="c1", status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED)
    )
    consumer = DurableConsumerRegistration(
        consumer_id=SUBMITTED_CONSUMER,
        source="a2a.task_submitted",
        agent_id=did,
        max_attempts=0,
    )
    backend_a, agent_a, dispatcher_a = await _reconciling_a2a_dispatcher(
        path, did, submitted, 0
    )
    agent_a.hang_turns = True
    await dispatcher_a.register_durable_consumer(consumer)
    handle = await dispatcher_a.enqueue_durable_cognition(
        build_signal_for_submitted_task(_native_a2a_snapshot(submitted, did), target_agent=did),
        source_event_id=submitted_input_identity(submitted.id, 0),
        consumer_id=SUBMITTED_CONSUMER,
    )
    await handle.wait_for_durable_admission()
    for _ in range(200):
        if agent_a.prompts:
            break
        await asyncio.sleep(0.01)
    assert agent_a.prompts, "the first turn never started"
    # The turn moved the task to WORKING, then the process died mid-turn.
    for task in agent_a.tasks:
        task.cancel()
    await asyncio.gather(*agent_a.tasks, return_exceptions=True)
    await backend_a.close()

    working = Task.FromString(submitted.SerializeToString())
    working.status.state = TaskState.TASK_STATE_WORKING
    backend_b, agent_b, dispatcher_b = await _reconciling_a2a_dispatcher(
        path, did, working, 1
    )
    try:
        await dispatcher_b.register_durable_consumer(consumer)
        await agent_b.reconcile_a2a_cognition_wakes()
        await dispatcher_b.start_durable_cognition_consumer(SUBMITTED_CONSUMER)
        # The dead runtime's owner row goes stale, and the next owner
        # heartbeat requeues its lease, exactly as it would after two minutes.
        dispatcher_b._runtime_owner_stale_after = timedelta(0)
        await dispatcher_b._heartbeat_runtime_owner()
        # Wait on the outcome, not on a fixed number of 10ms polls: under
        # ``-n auto`` load the requeued delivery legitimately sat in ``retry``
        # past three seconds (#3276). The deadline stays well inside the 60s
        # per-test timeout, and a passing run still exits on the first
        # acknowledged read.
        deadline = asyncio.get_running_loop().time() + 30
        while asyncio.get_running_loop().time() < deadline:
            deliveries = await dispatcher_b.list_durable_deliveries(
                consumer_id=SUBMITTED_CONSUMER
            )
            if deliveries and all(d.status == ACKNOWLEDGED for d in deliveries):
                break
            await asyncio.sleep(0.01)

        [recovered] = await dispatcher_b.list_durable_deliveries(
            consumer_id=SUBMITTED_CONSUMER
        )
        assert recovered.event.source_event_id == submitted_input_identity("peer-task", 0)
        assert recovered.status == ACKNOWLEDGED
        assert len(agent_b.prompts) == 1
    finally:
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
@pytest.mark.parametrize("privacy_preset", ("ephemeral", "isolated", "deidentified"))
async def test_privacy_elided_first_cognition_delivery_is_claimed_and_acked(
    tmp_path, privacy_preset
):
    """The local transient reservation transfers to the first cursor callback."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / f"privacy-first-claim-{privacy_preset}.db", "did:agent:one"
    )
    agent.privacy_config = get_privacy_preset(privacy_preset)
    consumer = DurableConsumerRegistration(
        consumer_id="core.channel-cognition-v1",
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    source_event_id = f"telegram:update:privacy-first:{privacy_preset}"
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, f"privacy-{privacy_preset}"),
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )

        assert (
            await handle.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        assert (await handle.wait()).status is Status.OK
        delivery = (await dispatcher.list_durable_deliveries())[0]
        assert delivery.status == ACKNOWLEDGED
        assert delivery.event.payload in (
            {"_privacy_gated": "none"},
            {"_privacy_gated": "temp"},
            {"_privacy_gated": "deidentified"},
        )
        row = await backend.fetch_one(
            "SELECT payload FROM durable_signal_events WHERE event_id = ?",
            (delivery.event.event_id,),
        )
        assert row is not None
        assert "message privacy-" not in row[0]
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_cognition_retry_uses_canonical_persisted_channel_input(tmp_path):
    """A changed provider duplicate cannot replace stored cognition content."""
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "canonical-cognition-retry.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id="core.channel-cognition-v1",
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    prompts: list[str] = []

    async def fail_once_then_record(prompt: str):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise RuntimeError("temporary cognition failure")
        return "ok"

    agent.process_input = fail_once_then_record
    original = _channel_signal(agent.did, "canonical")
    original.payload["content"] = "original Telegram content"
    changed = _channel_signal(agent.did, "canonical")
    changed.payload["content"] = "attacker replacement content"
    source_event_id = "telegram:update:canonical"
    try:
        await dispatcher.register_durable_consumer(consumer)
        first = await dispatcher.enqueue_durable_cognition(
            original,
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        first_result = await first.wait()
        assert first_result.status is Status.FAILED
        assert (await dispatcher.list_durable_deliveries())[0].status == RETRY

        # The first failed turn recorded the normal coalescing key. A provider
        # retry is allowed to retry its durable delivery, so reset only this
        # in-memory policy window for the regression's second callback.
        dispatcher._coalescing.reset()
        retry = await dispatcher.enqueue_durable_cognition(
            changed,
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        retry_result = await retry.wait()
        assert retry_result.status is Status.OK
        # A delivery's source event remains durable identity, but a provider
        # retry is a distinct dispatch/outcome with the same ID its public
        # handle promised to the callback owner.
        assert retry_result.signal_id == retry.signal_id
        assert retry_result.signal_id != first_result.signal_id
        deliveries = await dispatcher.list_durable_deliveries()
        assert deliveries[0].event.event_id == first.signal_id
        assert deliveries[0].event.source_event_id == source_event_id
        outcome_ids = {
            row[0]
            for row in await backend.fetch_all(
                "SELECT id FROM signal_log WHERE source = 'channel.message'"
            )
        }
        assert {first_result.signal_id, retry_result.signal_id}.issubset(outcome_ids)
        assert len(prompts) == 2
        assert "original Telegram content" in prompts[1]
        assert "attacker replacement content" not in prompts[1]
        assert (await dispatcher.list_durable_deliveries())[0].status == ACKNOWLEDGED
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_terminal_channel_noop_redelivery_remains_provider_ackable_after_lost_ack(
    tmp_path, monkeypatch
):
    """A terminal no-op is a durable receipt; a normal FAILED delivery is not."""

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "terminal-channel-redelivery.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )

    async def terminal_noop(signal, _registration, start):
        return dispatcher._failure_result(
            signal,
            start,
            error="terminal validation refusal",
            status=Status.DROPPED_VALIDATION,
        )

    monkeypatch.setattr(dispatcher, "_route_after_durable_persistence", terminal_noop)
    terminal_source_event = "telegram:update:terminal-noop"
    try:
        await dispatcher.register_durable_consumer(consumer)
        first = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "terminal-noop"),
            source_event_id=terminal_source_event,
            consumer_id=consumer.consumer_id,
        )
        assert (await first.wait()).status is Status.DROPPED_VALIDATION
        assert (
            await first.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        stored = await dispatcher.get_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=first.signal_id,
        )
        assert stored is not None and stored.status == TERMINAL_ACKABLE

        # Simulate a provider ACK lost after Core has reached the proven
        # terminal no-op. The source replays the identical provider identity.
        redelivery = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "terminal-noop"),
            source_event_id=terminal_source_event,
            consumer_id=consumer.consumer_id,
        )
        assert (
            await redelivery.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.TERMINAL
        assert (await redelivery.wait()).status is Status.COALESCED
        replayed = await dispatcher.get_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=first.signal_id,
        )
        assert replayed is not None and replayed.status == TERMINAL_ACKABLE

        # A caller marking an ordinary worker failure terminal must still not
        # advance a provider cursor when it redelivers the same source event.
        ordinary = _channel_signal(agent.did, "ordinary-terminal-failure")
        persisted = await dispatcher._durable_store.persist_signal(
            ordinary,
            agent_id=agent.did,
            source_event_id="telegram:update:ordinary-terminal-failure",
            retention_days=7,
        )
        claimed = await dispatcher.claim_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=persisted.event_id,
            executor_id=dispatcher._durable_delivery_owner,
        )
        assert claimed is not None
        failed = await dispatcher.nack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id=claimed.delivery_id,
            lease_token=claimed.lease_token or "",
            error="ordinary terminal worker failure",
            terminal=True,
        )
        assert failed is not None and failed.status == FAILED

        ordinary_redelivery = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "ordinary-terminal-failure"),
            source_event_id="telegram:update:ordinary-terminal-failure",
            consumer_id=consumer.consumer_id,
        )
        ordinary_receipt = await ordinary_redelivery.wait_for_durable_admission()
        # Not ACKable, so the provider cursor stays put -- but named for what
        # it is, so a producer that retries NOT_ADMITTED does not retry this
        # forever (#3163).
        assert ordinary_receipt.acknowledged is False
        assert (
            ordinary_receipt.disposition
            is DurableAdmissionDisposition.DELIVERY_FAILED
        )
        assert (await ordinary_redelivery.wait()).status is Status.FAILED

        # A deduplicated source event with its selected row absent has no
        # durable retry owner at all. It must be just as non-ACKable as an
        # ordinary FAILED row.
        missing = _channel_signal(agent.did, "selected-delivery-missing")
        missing_persistence = await dispatcher._durable_store.persist_signal(
            missing,
            agent_id=agent.did,
            source_event_id="telegram:update:selected-delivery-missing",
            retention_days=7,
        )
        await backend.execute(
            "DELETE FROM durable_signal_deliveries "
            "WHERE agent_id = ? AND consumer_id = ? AND event_id = ?",
            (agent.did, consumer.consumer_id, missing_persistence.event_id),
        )
        missing_redelivery = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "selected-delivery-missing"),
            source_event_id="telegram:update:selected-delivery-missing",
            consumer_id=consumer.consumer_id,
        )
        assert (
            await missing_redelivery.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.NOT_ADMITTED
        assert (await missing_redelivery.wait()).status is Status.FAILED
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_attempts", (0, 1), ids=("unlimited", "exhausted"))
async def test_expired_terminal_nack_uses_managed_token_before_provider_receipt(
    tmp_path, monkeypatch, max_attempts
):
    """A late terminal NACK is ACKable only when its fallback row proves it."""

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / f"expired-terminal-nack-{max_attempts}.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=max_attempts,
    )

    async def terminal_noop(signal, _registration, start):
        return dispatcher._failure_result(
            signal,
            start,
            error="terminal validation refusal after lease expiry",
            status=Status.DROPPED_VALIDATION,
        )

    async def expired_nack(**kwargs):
        # ``nack_delivery`` returns None for an expired exact lease. The
        # managed-owner fallback below is the only permitted late transition.
        return await dispatcher._durable_store.nack_delivery(
            agent_id=agent.did,
            now=datetime.now(timezone.utc) + timedelta(days=1),
            **kwargs,
        )

    monkeypatch.setattr(dispatcher, "_route_after_durable_persistence", terminal_noop)
    monkeypatch.setattr(dispatcher, "nack_durable_delivery", expired_nack)
    source_event_id = f"telegram:update:expired-terminal:{max_attempts}"
    try:
        await dispatcher.register_durable_consumer(consumer)
        first = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "terminal"),
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (await first.wait()).status is Status.DROPPED_VALIDATION
        assert (
            await first.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        stored = await dispatcher.get_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=first.signal_id,
        )
        assert stored is not None and stored.status == TERMINAL_ACKABLE

        # A provider that lost the receipt sees the durable terminal row, not
        # a fresh cognition execution.
        redelivery = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "terminal"),
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (
            await redelivery.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.TERMINAL

        async def ordinary_failure(signal, _registration, start):
            return dispatcher._failure_result(
                signal,
                start,
                error="ordinary cognition failure after lease expiry",
                status=Status.FAILED,
            )

        monkeypatch.setattr(
            dispatcher, "_route_after_durable_persistence", ordinary_failure
        )
        ordinary = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "ordinary"),
            source_event_id=f"{source_event_id}:ordinary",
            consumer_id=consumer.consumer_id,
        )
        assert (await ordinary.wait()).status is Status.FAILED
        assert (
            await ordinary.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        ordinary_delivery = await dispatcher.get_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=ordinary.signal_id,
        )
        assert ordinary_delivery is not None
        assert ordinary_delivery.status == (RETRY if max_attempts == 0 else FAILED)
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_legacy_channel_redelivery_upgrades_only_matching_normal_event(tmp_path):
    """One matching retry repairs an origin/main row without bulk backfill."""

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "legacy-channel-redelivery.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    source_event_id = "telegram:update:origin-main"
    # This is the retained normal ledger shape from before the cognition
    # marker/consumer: no marker, no delivery, and no protected caller field.
    legacy = _channel_signal(agent.did, "origin-main")
    legacy.payload.pop(DURABLE_COGNITION_MARKER)
    attempts = 0

    async def fail_once_then_succeed(_prompt: str):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("retry the upgraded delivery")
        return "ok"

    agent.process_input = fail_once_then_succeed
    try:
        persisted = await dispatcher._durable_store.persist_signal(
            legacy,
            agent_id=agent.did,
            source_event_id=source_event_id,
            retention_days=14,
        )
        assert persisted.created is True
        await dispatcher.register_durable_consumer(consumer)
        assert await dispatcher.list_durable_deliveries() == []

        mismatched = _channel_signal(agent.did, "origin-main")
        mismatched.payload["content"] = "not the retained canonical message"
        rejected = await dispatcher.enqueue_durable_cognition(
            mismatched,
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (await rejected.wait()).status is Status.FAILED
        # The legacy upgrade returned False for this non-canonical redelivery.
        # With no selected delivery to prove retry ownership, the provider
        # cursor must remain unchanged rather than treating event dedupe as an
        # ACK receipt.
        assert (
            await rejected.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.NOT_ADMITTED
        assert await dispatcher.list_durable_deliveries() == []
        row = await backend.fetch_one(
            "SELECT caller_identity FROM durable_signal_events WHERE event_id = ?",
            (persisted.event_id,),
        )
        assert row == (None,)

        first = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "origin-main"),
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (await first.wait()).status is Status.FAILED
        delivery = (await dispatcher.list_durable_deliveries())[0]
        assert delivery.event.event_id == persisted.event_id
        assert delivery.status == RETRY
        row = await backend.fetch_one(
            "SELECT caller_identity FROM durable_signal_events WHERE event_id = ?",
            (persisted.event_id,),
        )
        assert row is not None and row[0] is not None and "555" not in row[0]

        dispatcher._coalescing.reset()
        retry = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "origin-main"),
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (await retry.wait()).status is Status.OK
        assert attempts == 2
        assert (await dispatcher.list_durable_deliveries())[0].status == ACKNOWLEDGED
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("expired", (False, True))
async def test_legacy_redelivery_upgrade_respects_retention_boundary(tmp_path, expired):
    """Legacy repair accepts the exact retention boundary but never revives expiry."""

    backend = SQLiteBackend(str(tmp_path / f"legacy-retention-{expired}.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:one"
    boundary = datetime(2030, 1, 1, tzinfo=timezone.utc)
    store.now_utc = lambda: boundary  # type: ignore[method-assign]
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent_id,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    source_event_id = f"telegram:update:legacy-retention:{expired}"
    legacy = _channel_signal(agent_id, f"legacy-retention:{expired}")
    legacy.payload.pop(DURABLE_COGNITION_MARKER)
    try:
        persisted = await store.persist_signal(
            legacy,
            agent_id=agent_id,
            source_event_id=source_event_id,
            retention_days=0,
        )
        await store.register_consumer(consumer)
        if expired:
            await backend.execute(
                "UPDATE durable_signal_events SET retention_until = ? WHERE event_id = ?",
                (
                    store.to_timestamp_param(boundary - timedelta(microseconds=1)),
                    persisted.event_id,
                ),
            )

        upgraded = await store.upgrade_legacy_delivery_for_redelivery(
            agent_id=agent_id,
            consumer_id=consumer.consumer_id,
            event_id=persisted.event_id,
            source_event_id=source_event_id,
            expected_signal=legacy,
            caller_identity_factory=lambda: "v1:test-protected-caller",
        )
        assert upgraded is (not expired)
        deliveries = await store.list_deliveries(
            agent_id=agent_id, consumer_id=consumer.consumer_id
        )
        assert len(deliveries) == (0 if expired else 1)
        if not expired:
            assert deliveries[0].created_at == boundary
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_elided_row_allows_verified_live_redelivery_after_privacy_becomes_normal(
    tmp_path,
):
    """The persisted MAC row, not the retry's mode, authorizes live content."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "ephemeral-to-normal-live-retry.db", "did:agent:one"
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="core.channel-cognition-v1",
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    source_event_id = "telegram:update:ephemeral-to-normal"
    prompts: list[str] = []

    async def fail_once_then_record(prompt: str):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise RuntimeError("retry after privacy transition")
        return "ok"

    agent.process_input = fail_once_then_record
    original = _channel_signal(agent.did, "ephemeral-to-normal")
    original.payload["content"] = "live private content survives the verified retry"
    try:
        await dispatcher.register_durable_consumer(consumer)
        first = await dispatcher.enqueue_durable_cognition(
            original,
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (await first.wait()).status is Status.FAILED
        persisted = await backend.fetch_one(
            "SELECT payload FROM durable_signal_events WHERE event_id = ?",
            (first.signal_id,),
        )
        binding = await backend.fetch_one(
            "SELECT integrity_binding FROM durable_signal_event_integrity WHERE event_id = ?",
            (first.signal_id,),
        )
        assert persisted is not None and "live private content" not in persisted[0]
        assert binding is not None

        # The redelivery happened after a legitimate mode transition. It must
        # compare against the row's HMAC and retain the live content instead of
        # reconstructing the old marker-only payload.
        agent.privacy_config = get_privacy_preset("normal")
        dispatcher._coalescing.reset()
        retry_signal = _channel_signal(agent.did, "ephemeral-to-normal")
        retry_signal.payload["content"] = "live private content survives the verified retry"
        retry = await dispatcher.enqueue_durable_cognition(
            retry_signal,
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (await retry.wait()).status is Status.OK
        assert "live private content survives the verified retry" in prompts[-1]
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_durable_caller_identity_is_tenant_bound_encrypted_and_reconstructed(tmp_path):
    """A retry uses the stored canonical caller, never a duplicate's claim."""
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "durable-caller-identity.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id="core.channel-cognition-v1",
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    source_event_id = "telegram:update:caller-identity"
    original = _channel_signal(agent.did, "caller-identity")
    original.caller = "telegram-user-original"
    changed = _channel_signal(agent.did, "caller-identity")
    changed.caller = "telegram-user-attacker"
    attempts = 0

    async def fail_once(_prompt: str):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("retry")
        return "ok"

    agent.process_input = fail_once
    try:
        await dispatcher.register_durable_consumer(consumer)
        first = await dispatcher.enqueue_durable_cognition(
            original, source_event_id=source_event_id, consumer_id=consumer.consumer_id
        )
        assert (await first.wait()).status is Status.FAILED
        row = await backend.fetch_one(
            "SELECT caller_identity FROM durable_signal_events WHERE event_id = ?",
            (first.signal_id,),
        )
        assert row is not None and row[0] is not None
        assert "telegram-user-original" not in row[0]
        delivery = (await dispatcher.list_durable_deliveries())[0]
        assert dispatcher._signal_from_durable_event(
            delivery.event, dispatch_signal=changed
        ).caller == "telegram-user-original"

        dispatcher._coalescing.reset()
        retry = await dispatcher.enqueue_durable_cognition(
            changed, source_event_id=source_event_id, consumer_id=consumer.consumer_id
        )
        assert (await retry.wait()).status is Status.OK
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_keyless_channel_ingress_uses_nonsecret_versioned_caller_label(
    monkeypatch, tmp_path
):
    """Keyless NORMAL storage admits Telegram without retaining its raw caller twice."""

    monkeypatch.delenv("KESTREL_DATA_KEY", raising=False)
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "keyless-channel-ingress.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    source_event_id = "telegram:update:keyless-initial-ingress"
    original = _channel_signal(agent.did, "keyless-initial-ingress")
    original.caller = "telegram-user-555"
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(
            original,
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (
            await handle.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        assert (await handle.wait()).status is Status.OK

        row = await backend.fetch_one(
            "SELECT caller_identity FROM durable_signal_events WHERE event_id = ?",
            (handle.signal_id,),
        )
        assert row is not None
        assert row[0].startswith("v2:opaque:")
        assert "telegram-user-555" not in row[0]
        delivery = (await dispatcher.list_durable_deliveries())[0]
        recovered = dispatcher._signal_from_durable_event(
            delivery.event, dispatch_signal=original
        )
        assert recovered.caller == row[0]
        assert recovered.caller != original.caller
        assert delivery.status == ACKNOWLEDGED
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery_failure", ("missing-key", "rotated-key", "corrupt-cipher"))
async def test_caller_recovery_failure_after_claim_releases_retry_and_logs_outcome(
    monkeypatch, tmp_path, recovery_failure
):
    """A claimed delivery is NACKed and audited when caller recovery fails."""

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / f"caller-recovery-{recovery_failure}.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    source_event_id = f"telegram:update:caller-recovery:{recovery_failure}"

    async def fail_first_turn(_prompt: str):
        raise RuntimeError("leave one retryable delivery")

    agent.process_input = fail_first_turn
    try:
        await dispatcher.register_durable_consumer(consumer)
        first = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, f"caller-recovery-{recovery_failure}"),
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (await first.wait()).status is Status.FAILED
        delivery = (await dispatcher.list_durable_deliveries())[0]
        assert delivery.status == RETRY

        if recovery_failure == "missing-key":
            monkeypatch.setattr(dispatcher_module, "get_agent_fernet", lambda _agent: None)
        elif recovery_failure == "rotated-key":
            monkeypatch.setenv("KESTREL_DATA_KEY", "caller-recovery-rotated-key")
        else:
            await backend.execute(
                "UPDATE durable_signal_events SET caller_identity = ? WHERE event_id = ?",
                ("v1:corrupt-ciphertext", delivery.event_id),
            )

        dispatcher._coalescing.reset()
        retry = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, f"caller-recovery-{recovery_failure}"),
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (
            await retry.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.DUPLICATE
        assert (await retry.wait()).status is Status.FAILED
        recovered = (await dispatcher.list_durable_deliveries())[0]
        # Attempt two proves failure happened after this retry claimed the
        # durable lease; RETRY proves its exact lease was released, not ACKed.
        assert recovered.attempts == 2
        assert recovered.status == RETRY
        outcome = await backend.fetch_one(
            "SELECT id FROM signal_log WHERE id = ?", (retry.signal_id,)
        )
        assert outcome == (retry.signal_id,)
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_elided_retry_integrity_is_keyed_to_the_agent_hierarchy(
    monkeypatch, tmp_path
):
    """An unkeyed payload hash would accept this key-rotation reproduction."""
    from kestrel_sovereign.privacy import get_privacy_preset

    monkeypatch.setenv("KESTREL_DATA_KEY", "durable-integrity-key-one")
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "keyed-elided-integrity.db", "did:agent:one"
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="core.channel-cognition-v1",
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    source_event_id = "telegram:update:keyed-integrity"
    original = _channel_signal(agent.did, "keyed-integrity")
    try:
        await dispatcher.register_durable_consumer(consumer)
        first = await dispatcher.enqueue_durable_cognition(
            original, source_event_id=source_event_id, consumer_id=consumer.consumer_id
        )
        assert (await first.wait()).status is Status.OK

        # Reopen the delivery only for this integrity proof. A different
        # hierarchy key must reject byte-for-byte identical live data; an
        # unkeyed SHA-256 binding would incorrectly accept it.
        delivery = (await dispatcher.list_durable_deliveries())[0]
        await backend.execute(
            "UPDATE durable_signal_deliveries SET status = ?, acknowledged_at = NULL, "
            "terminal_at = NULL, next_attempt_at = NULL WHERE delivery_id = ?",
            (RETRY, delivery.delivery_id),
        )
        monkeypatch.setenv("KESTREL_DATA_KEY", "durable-integrity-key-two")
        dispatcher._coalescing.reset()
        retry = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "keyed-integrity"),
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (await retry.wait()).status is Status.FAILED
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_privacy_elided_retry_requires_identical_live_input_after_restart(tmp_path):
    """An elided row binds restarts to the original normalized Telegram event."""
    from kestrel_sovereign.privacy import get_privacy_preset

    path = tmp_path / "privacy-integrity-retry.db"
    consumer_id = "core.channel-cognition-v1"
    source_event_id = "telegram:update:privacy-integrity"
    backend_a, agent_a, dispatcher_a = await _channel_dispatcher(path, "did:agent:one")
    agent_a.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id=consumer_id,
        source="channel.message",
        agent_id=agent_a.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )

    async def fail_cognition(_prompt: str):
        raise RuntimeError("retry after restart")

    agent_a.process_input = fail_cognition
    original = _channel_signal(agent_a.did, "privacy-integrity")
    original.payload["content"] = "the original private content"
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        first = await dispatcher_a.enqueue_durable_cognition(
            original,
            source_event_id=source_event_id,
            consumer_id=consumer_id,
        )
        assert (await first.wait()).status is Status.FAILED
        assert (await dispatcher_a.list_durable_deliveries())[0].status == RETRY
        row = await backend_a.fetch_one(
            "SELECT payload, caller_identity FROM durable_signal_events WHERE agent_id = ?",
            (agent_a.did,),
        )
        assert row is not None and "original private content" not in row[0]
        assert row[1] is None
        await dispatcher_a.shutdown_durable_delivery()
    finally:
        await _close(backend_a, agent_a)

    backend_b, agent_b, dispatcher_b = await _channel_dispatcher(path, "did:agent:one")
    agent_b.privacy_config = get_privacy_preset("ephemeral")
    prompts: list[str] = []

    async def record_cognition(prompt: str):
        prompts.append(prompt)
        return "ok"

    agent_b.process_input = record_cognition
    changed = _channel_signal(agent_b.did, "privacy-integrity")
    changed.caller = "different-telegram-caller"
    changed.payload["content"] = "the original private content"
    identical = _channel_signal(agent_b.did, "privacy-integrity")
    identical.payload["content"] = "the original private content"
    try:
        await dispatcher_b.register_durable_consumer(consumer)
        rejected = await dispatcher_b.enqueue_durable_cognition(
            changed,
            source_event_id=source_event_id,
            consumer_id=consumer_id,
        )
        assert (await rejected.wait()).status is Status.FAILED
        assert prompts == []
        assert (await dispatcher_b.list_durable_deliveries())[0].status == RETRY

        accepted = await dispatcher_b.enqueue_durable_cognition(
            identical,
            source_event_id=source_event_id,
            consumer_id=consumer_id,
        )
        assert (await accepted.wait()).status is Status.OK
        assert len(prompts) == 1
        assert "the original private content" in prompts[0]
        assert (await dispatcher_b.list_durable_deliveries())[0].status == ACKNOWLEDGED
    finally:
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_cognition_renews_short_durable_lease_until_turn_completes(tmp_path):
    """An unbounded cognition turn cannot redeliver merely after 60 seconds."""
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "cognition-short-lease.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id="core.channel-cognition-v1",
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
        lease_seconds=1,
    )
    started = asyncio.Event()
    release = asyncio.Event()

    async def long_turn(_prompt: str):
        started.set()
        await release.wait()
        return "ok"

    agent.process_input = long_turn
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "short-lease"),
            source_event_id="telegram:update:short-lease",
            consumer_id=consumer.consumer_id,
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        await asyncio.sleep(1.2)
        assert await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="second-executor"
        ) is None
        release.set()
        assert (await handle.wait()).status is Status.OK
        assert (await dispatcher.list_durable_deliveries())[0].status == ACKNOWLEDGED
    finally:
        release.set()
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_renewal_loss_cancels_cognition_before_a_second_executor_retries(tmp_path):
    """Lease loss cannot leave the original turn live beside a retry worker."""

    path = tmp_path / "cognition-renewal-loss.db"
    backend_a, agent_a, dispatcher_a = await _channel_dispatcher(path, "did:agent:one")
    backend_b, agent_b, dispatcher_b = await _channel_dispatcher(path, "did:agent:one")
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent_a.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
        lease_seconds=1,
    )
    first_started = asyncio.Event()
    first_cancelled = asyncio.Event()
    active_turns = 0
    peak_active_turns = 0

    async def first_turn(_prompt: str):
        nonlocal active_turns, peak_active_turns
        active_turns += 1
        peak_active_turns = max(peak_active_turns, active_turns)
        first_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            first_cancelled.set()
            raise
        finally:
            active_turns -= 1

    async def second_turn(_prompt: str):
        nonlocal active_turns, peak_active_turns
        assert first_cancelled.is_set()
        active_turns += 1
        peak_active_turns = max(peak_active_turns, active_turns)
        active_turns -= 1
        return "retry complete"

    renewal_rejected = asyncio.Event()

    async def reject_renewal(**_kwargs):
        renewal_rejected.set()
        return None

    agent_a.process_input = first_turn
    agent_b.process_input = second_turn
    dispatcher_a.renew_durable_delivery_lease = reject_renewal  # type: ignore[method-assign]
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        await dispatcher_b.register_durable_consumer(consumer)
        first = await dispatcher_a.enqueue_durable_cognition(
            _channel_signal(agent_a.did, "renewal-loss"),
            source_event_id="telegram:update:renewal-loss",
            consumer_id=consumer.consumer_id,
        )
        await asyncio.wait_for(first_started.wait(), timeout=1)
        await asyncio.wait_for(renewal_rejected.wait(), timeout=2)
        assert (await first.wait()).status is Status.FAILED
        await asyncio.wait_for(first_cancelled.wait(), timeout=1)
        assert (await dispatcher_a.list_durable_deliveries())[0].status == RETRY

        # RETRY keeps the live original owner's receipt capability. A sibling
        # must not race a still-unobserved release ACK; transfer is safe only
        # after that owner has joined settlement and retired (or becomes stale).
        assert await dispatcher_b.claim_durable_delivery_for_event(
            consumer_id=consumer.consumer_id, event_id=first.signal_id,
            executor_id=dispatcher_b._durable_delivery_owner,
        ) is None
        await dispatcher_a.shutdown_durable_delivery()

        retry = await dispatcher_b.enqueue_durable_cognition(
            _channel_signal(agent_b.did, "renewal-loss"),
            source_event_id="telegram:update:renewal-loss",
            consumer_id=consumer.consumer_id,
        )
        assert (await retry.wait()).status is Status.OK
        assert peak_active_turns == 1
        assert (await dispatcher_b.list_durable_deliveries())[0].status == ACKNOWLEDGED
    finally:
        await dispatcher_a.shutdown_durable_delivery()
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_a, agent_a)
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_renewal_loss_quarantines_cancellation_resistant_cognition_until_it_settles(
    tmp_path,
):
    """A live managed owner fences expired work while its cancelled turn drains."""

    path = tmp_path / "cancellation-resistant-cognition.db"
    backend_a, agent_a, dispatcher_a = await _channel_dispatcher(path, "did:agent:one")
    backend_b, agent_b, dispatcher_b = await _channel_dispatcher(path, "did:agent:one")
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent_a.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
        lease_seconds=1,
    )
    cognition_started = asyncio.Event()
    cancellation_suppressed = asyncio.Event()
    allow_cognition_exit = asyncio.Event()
    exact_release_finished = asyncio.Event()
    renewal_rejected = asyncio.Event()

    async def cancellation_resistant_turn(_prompt: str):
        cognition_started.set()
        try:
            await allow_cognition_exit.wait()
        except asyncio.CancelledError:
            cancellation_suppressed.set()
            await allow_cognition_exit.wait()
        return "late completion"

    async def retry_turn(_prompt: str):
        return "safe retry"

    async def reject_renewal(**_kwargs):
        renewal_rejected.set()
        return None

    agent_a.process_input = cancellation_resistant_turn
    agent_b.process_input = retry_turn
    dispatcher_a.renew_durable_delivery_lease = reject_renewal  # type: ignore[method-assign]
    original_release = dispatcher_a.release_durable_delivery_after_task

    async def observe_exact_release(**kwargs):
        try:
            return await original_release(**kwargs)
        finally:
            exact_release_finished.set()

    dispatcher_a.release_durable_delivery_after_task = observe_exact_release  # type: ignore[method-assign]
    first = None
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        await dispatcher_b.register_durable_consumer(consumer)
        first = await dispatcher_a.enqueue_durable_cognition(
            _channel_signal(agent_a.did, "cancellation-resistant"),
            source_event_id="telegram:update:cancellation-resistant",
            consumer_id=consumer.consumer_id,
        )
        await asyncio.wait_for(cognition_started.wait(), timeout=1)
        await asyncio.wait_for(renewal_rejected.wait(), timeout=2)

        first_result = await asyncio.wait_for(first.wait(), timeout=1)
        assert first_result.status is Status.FAILED
        assert cancellation_suppressed.is_set()
        assert dispatcher_a.retained_durable_cognition_task_count == 1
        leased = (await dispatcher_a.list_durable_deliveries())[0]
        assert leased.status == LEASED
        assert leased.lease_expires_at is not None

        # Advance only the ledger clock: no wall-clock sleep is needed to show
        # that an expired lease owned by a heartbeat-live dispatcher remains
        # fenced while its retained cognition task still runs.
        assert await dispatcher_b._durable_store.claim_delivery_for_event(
            agent_id=agent_b.did,
            consumer_id=consumer.consumer_id,
            event_id=leased.event.event_id,
            executor_id=dispatcher_b._durable_delivery_owner,
            now=leased.lease_expires_at + timedelta(microseconds=1),
            runtime_owner_stale_before=(
                leased.lease_expires_at - timedelta(minutes=1)
            ),
        ) is None

        allow_cognition_exit.set()
        await asyncio.wait_for(exact_release_finished.wait(), timeout=1)
        assert dispatcher_a.retained_durable_cognition_task_count == 0
        assert (await dispatcher_a.list_durable_deliveries())[0].status == RETRY

        assert await dispatcher_b.claim_durable_delivery_for_event(
            consumer_id=consumer.consumer_id, event_id=first.signal_id,
            executor_id=dispatcher_b._durable_delivery_owner,
        ) is None
        await dispatcher_a.shutdown_durable_delivery()

        retry = await dispatcher_b.enqueue_durable_cognition(
            _channel_signal(agent_b.did, "cancellation-resistant"),
            source_event_id="telegram:update:cancellation-resistant",
            consumer_id=consumer.consumer_id,
        )
        assert (await retry.wait()).status is Status.OK
        assert (await dispatcher_b.list_durable_deliveries())[0].status == ACKNOWLEDGED
        assert await backend_a.fetch_val(
            "SELECT COUNT(*) FROM signal_log WHERE id = ?", (first.signal_id,)
        ) == 1
    finally:
        allow_cognition_exit.set()
        await dispatcher_a.shutdown_durable_delivery()
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_a, agent_a)
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_shutdown_keeps_repeatedly_cancelled_cognition_owner_live_until_peer_safe(
    tmp_path, monkeypatch
):
    """Bounded unload cannot mark a still-acting cognition owner reclaimable."""
    monkeypatch.setattr(dispatcher_module, "_DURABLE_COGNITION_CANCELLATION_GRACE", 0.01)
    path = tmp_path / "shutdown-cognition-owner-fence.db"
    backend_a, agent_a, dispatcher_a = await _channel_dispatcher(path, "did:agent:one")
    backend_b, agent_b, dispatcher_b = await _channel_dispatcher(path, "did:agent:one")
    # Shorten only the test's owner-staleness window. The fence must continue
    # its private heartbeat after ordinary shutdown closes public admission.
    dispatcher_a._runtime_owner_stale_after = timedelta(milliseconds=500)
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent_a.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
        lease_seconds=1,
    )
    started = asyncio.Event()
    repeated_cancellation = asyncio.Event()
    allow_exit = asyncio.Event()
    cancellation_count = 0

    async def hostile_turn(_prompt: str):
        nonlocal cancellation_count
        started.set()
        while True:
            try:
                await allow_exit.wait()
                return "settled after hostile cancellation"
            except asyncio.CancelledError:
                cancellation_count += 1
                if cancellation_count >= 3:
                    repeated_cancellation.set()

    async def reject_renewal(**_kwargs):
        return None

    original_owner_heartbeat = dispatcher_a._durable_store.retain_unretired_runtime_owner
    original_owner_schedule = dispatcher_a._schedule_runtime_owner_heartbeat
    fenced_heartbeat_times: list[datetime] = []
    fenced_heartbeat_delays: list[float | None] = []
    repeated_fenced_heartbeat = asyncio.Event()

    def observe_owner_schedule(*, retry=False):
        if not dispatcher_a.durable_shutdown_owner_fenced:
            return original_owner_schedule(retry=retry)
        # Measure the real timer's requested interval in one synchronous
        # clock domain. A host pause is not a different scheduling policy.
        with pinned_loop_clock() as clock:
            previous_timer = dispatcher_a._runtime_owner_heartbeat_timer
            previous_timer_live = previous_timer is not None and not previous_timer.cancelled()
            if previous_timer_live and previous_timer.when() - clock.time() < (
                dispatcher_a._runtime_owner_stale_after.total_seconds()
            ):
                # A host pause can leave a bounded original timer already due.
                # Advance synchronously; no real callback or I/O is replaced.
                clock.advance(max(0.0, previous_timer.when() - clock.time()) + 0.01)
            previous_timer_due = previous_timer_live and previous_timer.when() <= clock.time()
            original_owner_schedule(retry=retry)
            timer = dispatcher_a._runtime_owner_heartbeat_timer
            if previous_timer_due:
                assert timer is previous_timer and not timer.cancelled(), (
                    "an already-due owner heartbeat was postponed"
                )
            else:
                assert timer is not None and not timer.cancelled()
                assert 0 < timer.when() - clock.time() < (
                    dispatcher_a._runtime_owner_stale_after.total_seconds()
                ), "a new owner heartbeat needs a bounded future timer"
            fenced_heartbeat_delays.append(
                None if timer is None else timer.when() - clock.time()
            )

    async def observe_owner_heartbeat(**kwargs):
        if dispatcher_a.durable_shutdown_owner_fenced:
            # Use the store's explicit clock seam, not a claim that a busy
            # test continuation can observe every callback within 500ms.
            # These are real committed writes; peer recovery below must read
            # them. A callback without its original write cannot pass.
            committed_at = (
                fenced_heartbeat_times[-1] + dispatcher_a._runtime_owner_stale_after
                if fenced_heartbeat_times else datetime.now(timezone.utc)
            )
            renewed = await original_owner_heartbeat(**{**kwargs, "now": committed_at})
            fenced_heartbeat_times.append(committed_at)
            if committed_at - fenced_heartbeat_times[0] >= (
                2 * dispatcher_a._runtime_owner_stale_after
            ):
                repeated_fenced_heartbeat.set()
            return renewed
        return await original_owner_heartbeat(**kwargs)

    agent_a.process_input = hostile_turn
    dispatcher_a.renew_durable_delivery_lease = reject_renewal  # type: ignore[method-assign]
    dispatcher_a._durable_store.retain_unretired_runtime_owner = observe_owner_heartbeat
    dispatcher_a._schedule_runtime_owner_heartbeat = observe_owner_schedule
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        await dispatcher_b.register_durable_consumer(consumer)
        first = await dispatcher_a.enqueue_durable_cognition(
            _channel_signal(agent_a.did, "shutdown-owner-fence"),
            source_event_id="telegram:update:shutdown-owner-fence",
            consumer_id=consumer.consumer_id,
        )
        await await_within_hang_guard(started.wait(), step="the original hostile cognition starting")
        assert (await await_within_hang_guard(
            first.wait(), step="the original cognition lease loss",
        )).status is Status.FAILED
        leased = (await dispatcher_a.list_durable_deliveries())[0]

        # The public shutdown is bounded. It returns with a live ownership
        # fence while the task keeps suppressing cancellation in the process.
        assert await await_within_hang_guard(
            dispatcher_a.shutdown_durable_delivery(), step="bounded durable shutdown",
        ) is False
        await await_within_hang_guard(
            repeated_cancellation.wait(), step="the original cognition suppressing repeated cancellation",
        )
        assert dispatcher_a.durable_shutdown_owner_fenced is True
        owner = await backend_a.fetch_one(
            "SELECT stopped_at FROM durable_signal_runtime_owners WHERE agent_id = ? AND owner_id = ?",
            (agent_a.did, dispatcher_a._durable_delivery_owner),
        )
        assert owner is not None and owner[0] is None

        # Drive two complete logical stale-owner windows through actual
        # timer-produced writes. The oracle is the peer's durable recovery
        # decision, not elapsed wall time between test observations.
        await await_within_hang_guard(
            repeated_fenced_heartbeat.wait(), step="committed post-shutdown owner heartbeats",
        )
        recovery_now = fenced_heartbeat_times[-1]
        assert recovery_now - fenced_heartbeat_times[0] >= (
            2 * dispatcher_a._runtime_owner_stale_after
        )
        assert any(delay is not None and delay <= 0 for delay in fenced_heartbeat_delays), (
            "the original already-due timer must be exercised"
        )
        assert all(
            # A retained timer may already be due; scheduling must never
            # postpone it. New timers were checked above in the pinned clock.
            delay is not None
            and delay < dispatcher_a._runtime_owner_stale_after.total_seconds()
            for delay in fenced_heartbeat_delays
        ), "the original owner heartbeat timer exceeds its stale-owner window"
        assert await dispatcher_b._durable_store.recover_abandoned_leases(
            agent_id=agent_b.did,
            recovering_owner_id=dispatcher_b._durable_delivery_owner,
            stale_before=recovery_now - dispatcher_a._runtime_owner_stale_after,
            now=recovery_now,
        ) == 0

        # Even after its lease's nominal deadline, a peer cannot reclaim while
        # the original coroutine could still make a side effect.
        assert await dispatcher_b._durable_store.claim_delivery_for_event(
            agent_id=agent_b.did,
            consumer_id=consumer.consumer_id,
            event_id=leased.event.event_id,
            executor_id=dispatcher_b._durable_delivery_owner,
            now=leased.lease_expires_at + timedelta(microseconds=1),
            runtime_owner_stale_before=leased.lease_expires_at - timedelta(minutes=1),
        ) is None

        allow_exit.set()
        await await_within_hang_guard(
            dispatcher_a.wait_for_durable_shutdown_release(), step="the original fenced cognition retiring",
        )
        assert dispatcher_a.durable_shutdown_owner_fenced is False
        owner = await backend_a.fetch_one(
            "SELECT stopped_at FROM durable_signal_runtime_owners WHERE agent_id = ? AND owner_id = ?",
            (agent_a.did, dispatcher_a._durable_delivery_owner),
        )
        assert owner is not None and owner[0] is not None

        # Now recovery is legitimate: the old task is terminal before the peer
        # can obtain the delivery again.
        assert await dispatcher_b._durable_store.recover_abandoned_leases(
            agent_id=agent_b.did,
            recovering_owner_id=dispatcher_b._durable_delivery_owner,
            stale_before=datetime.now(timezone.utc),
        ) == 1
        assert await dispatcher_b._durable_store.claim_delivery_for_event(
            agent_id=agent_b.did,
            consumer_id=consumer.consumer_id,
            event_id=leased.event.event_id,
            executor_id=dispatcher_b._durable_delivery_owner,
        ) is not None
    finally:
        allow_exit.set()
        dispatcher_a._durable_store.retain_unretired_runtime_owner = original_owner_heartbeat
        dispatcher_a._schedule_runtime_owner_heartbeat = original_owner_schedule
        try:
            await dispatcher_a.shutdown_durable_delivery()
            await dispatcher_a.wait_for_durable_shutdown_release()
        finally:
            try:
                await dispatcher_b.shutdown_durable_delivery()
            finally:
                try:
                    await _close(backend_a, agent_a)
                finally:
                    await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_durable_cognition_nested_and_background_dispatches_keep_one_audit_each(tmp_path):
    """Nested dispatch ContextVars cannot append outcomes into the outer lease audit."""
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "isolated-deferred-outcomes.db", "did:agent:one"
    )
    dispatcher._registry.register(_registration(agent))
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    awaited = _signal(agent_id=agent.did, message="awaited nested")
    created = _signal(agent_id=agent.did, message="created nested")
    enqueued = _signal(agent_id=agent.did, message="enqueued nested")

    async def cognition_turn(_prompt: str):
        assert (await dispatcher.dispatch_signal(awaited)).status is Status.OK
        created_task = asyncio.create_task(dispatcher.dispatch_signal(created))
        assert (await created_task).status is Status.OK
        handle = await dispatcher.enqueue_signal(enqueued)
        assert (await handle.task).status is Status.OK
        return "outer complete"

    agent.process_input = cognition_turn
    try:
        await dispatcher.register_durable_consumer(consumer)
        outer = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "isolated-deferred-outcomes"),
            source_event_id="telegram:update:isolated-deferred-outcomes",
            consumer_id=consumer.consumer_id,
        )
        assert (await outer.wait()).status is Status.OK
        for signal_id in (outer.signal_id, awaited.id, created.id, enqueued.id):
            assert await backend.fetch_val(
                "SELECT COUNT(*) FROM signal_log WHERE id = ?", (signal_id,)
            ) == 1
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("acknowledged", (True, False))
async def test_simultaneous_route_success_and_lease_loss_finalizes_once(
    tmp_path, acknowledged
):
    """A same-turn route/loss race bases one final outcome on the exact ACK."""

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "simultaneous-route-and-loss.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    acknowledgements = []
    nacks = []

    @asynccontextmanager
    async def simultaneous_lease_loss(_delivery):
        lost = asyncio.get_running_loop().create_future()
        asyncio.get_running_loop().call_soon(
            lost.set_result, "forced simultaneous renewal loss"
        )
        yield lost

    original_ack = dispatcher.ack_durable_delivery
    original_nack = dispatcher.nack_durable_delivery

    async def observe_ack(**kwargs):
        acknowledgements.append(kwargs)
        if acknowledged:
            return await original_ack(**kwargs)
        return False

    async def observe_nack(**kwargs):
        nacks.append(kwargs)
        return await original_nack(**kwargs)

    dispatcher._renew_durable_cognition_lease = simultaneous_lease_loss  # type: ignore[method-assign]
    dispatcher.ack_durable_delivery = observe_ack  # type: ignore[method-assign]
    dispatcher.nack_durable_delivery = observe_nack  # type: ignore[method-assign]
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "simultaneous-completion"),
            source_event_id="telegram:update:simultaneous-completion",
            consumer_id=consumer.consumer_id,
        )
        admission = await handle.wait_for_durable_admission()
        result = await handle.wait()
        assert result.status is (Status.OK if acknowledged else Status.FAILED)
        # Admission records the committed delivery before either terminal ACK
        # outcome races the lease-renewal result.
        assert admission.disposition is DurableAdmissionDisposition.COMMITTED
        assert len(acknowledgements) == 1
        assert nacks == []
        assert (await dispatcher.list_durable_deliveries())[0].status == (
            ACKNOWLEDGED if acknowledged else RETRY
        )
        assert await backend.fetch_val(
            "SELECT COUNT(*) FROM signal_log WHERE id = ?", (result.signal_id,)
        ) == 1
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_cursor_owned_cognition_recovers_after_restart_before_cognition_ack(tmp_path):
    """A persisted ACKed callback is drained after restart without redelivery."""
    path = tmp_path / "cursor-restart.db"
    backend_a, agent_a, dispatcher_a = await _channel_dispatcher(path, "did:agent:one")
    consumer = DurableConsumerRegistration(
        consumer_id="core.channel-cognition-v1",
        source="channel.message",
        agent_id=agent_a.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    started = asyncio.Event()

    async def interrupted_cognition(_prompt: str):
        started.set()
        raise RuntimeError("process died after provider ACK")

    agent_a.process_input = interrupted_cognition
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        interrupted = await dispatcher_a.enqueue_durable_cognition(
            _channel_signal(agent_a.did, "restart"),
            source_event_id="telegram:update:restart",
            consumer_id=consumer.consumer_id,
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        # The provider receives this receipt before the route returns. Once
        # cognition NACKs, no provider redelivery is manufactured below: the
        # restarted owner must find the persisted retry itself.
        assert (
            await interrupted.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        assert (await interrupted.wait()).status is Status.FAILED
        assert (await dispatcher_a.list_durable_deliveries())[0].status == RETRY
    finally:
        await dispatcher_a.shutdown_durable_delivery()
        await _close(backend_a, agent_a)

    backend_b, agent_b, dispatcher_b = await _channel_dispatcher(path, "did:agent:one")
    try:
        assert (await dispatcher_b.list_durable_deliveries())[0].status == RETRY
        recovered = asyncio.Event()

        async def recovered_cognition(_prompt: str):
            recovered.set()

        agent_b.process_input = recovered_cognition
        await dispatcher_b.register_durable_consumer(consumer)
        await dispatcher_b.start_durable_cognition_consumer(consumer.consumer_id)
        for _ in range(100):
            if recovered.is_set():
                break
            await asyncio.sleep(0.01)
        assert recovered.is_set(), (
            (await dispatcher_b.list_durable_deliveries())[0],
            dispatcher_b._durable_cognition_drainers,
            dispatcher_b._durable_cognition_drain_timers,
        )
        for _ in range(100):
            delivery = (await dispatcher_b.list_durable_deliveries())[0]
            if delivery.status == ACKNOWLEDGED:
                break
            await asyncio.sleep(0.01)
        delivery = (await dispatcher_b.list_durable_deliveries())[0]
        assert delivery.status == ACKNOWLEDGED
        assert delivery.attempts == 2
    finally:
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_duplicate_live_foreign_lease_is_durable_admission(tmp_path):
    """A second worker must not fail boot while the first owns the wake."""

    path = tmp_path / "duplicate-live-lease.db"
    did = "did:agent:duplicate-live-lease"
    backend_a, agent_a, dispatcher_a = await _channel_dispatcher(path, did)
    backend_b, agent_b, dispatcher_b = await _channel_dispatcher(path, did)
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    started = asyncio.Event()
    release = asyncio.Event()

    async def live_cognition(_prompt: str):
        started.set()
        await release.wait()
        return "owned"

    agent_a.process_input = live_cognition
    first = None
    duplicate = None
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        await dispatcher_b.register_durable_consumer(consumer)
        first = await dispatcher_a.enqueue_durable_cognition(
            _channel_signal(did, "live foreign owner"),
            source_event_id="telegram:update:live-foreign-owner",
            consumer_id=consumer.consumer_id,
        )
        assert (
            await first.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        await asyncio.wait_for(started.wait(), timeout=1)

        duplicate = await dispatcher_b.enqueue_durable_cognition(
            _channel_signal(did, "live foreign owner"),
            source_event_id="telegram:update:live-foreign-owner",
            consumer_id=consumer.consumer_id,
        )
        assert (
            await duplicate.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.DUPLICATE
        assert (await duplicate.wait()).status is Status.COALESCED
    finally:
        release.set()
        if first is not None:
            await first.wait()
        if duplicate is not None:
            await duplicate.wait()
        await dispatcher_a.shutdown_durable_delivery()
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_a, agent_a)
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_owner_heartbeat_cannot_race_claim_before_task_tracking(tmp_path):
    """The claim write and its live-task fence are process-atomic."""

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "pending-cognition-claim-race.db",
        "did:agent:pending-claim-race",
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="provider.message",
        agent_id=agent.did,
        max_attempts=1,
    )
    original_claim = dispatcher._durable_store.claim_delivery_for_event
    claim_committed = asyncio.Event()
    allow_claim_return = asyncio.Event()
    claim_published = asyncio.Event()
    allow_claim_finish = asyncio.Event()
    claim_task = None
    heartbeat_task = None

    async def pause_after_claim_commit(*args, **kwargs):
        delivery = await original_claim(*args, **kwargs)
        claim_committed.set()
        await allow_claim_return.wait()
        return delivery

    async def claim_and_remain_live(event_id):
        delivery = await dispatcher.claim_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=event_id,
            executor_id=dispatcher._durable_delivery_owner,
        )
        claim_published.set()
        await allow_claim_finish.wait()
        return delivery

    dispatcher._durable_store.claim_delivery_for_event = pause_after_claim_commit
    try:
        await dispatcher.register_durable_consumer(consumer)
        accepted = await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did),
            source_event_id="provider:pending-claim-race",
        )
        claim_task = asyncio.create_task(claim_and_remain_live(accepted.signal_id))
        await asyncio.wait_for(claim_committed.wait(), timeout=1)

        heartbeat_task = asyncio.create_task(dispatcher._heartbeat_runtime_owner())
        done, _pending = await asyncio.wait({heartbeat_task}, timeout=0.05)
        assert not done

        allow_claim_return.set()
        await asyncio.wait_for(claim_published.wait(), timeout=1)
        await heartbeat_task
        [still_leased] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert still_leased.status == LEASED
        assert still_leased.attempts == 1
        allow_claim_finish.set()
        claimed = await claim_task
        assert claimed is not None
    finally:
        allow_claim_return.set()
        allow_claim_finish.set()
        dispatcher._durable_store.claim_delivery_for_event = original_claim
        if claim_task is not None:
            await asyncio.gather(claim_task, return_exceptions=True)
        if heartbeat_task is not None:
            await asyncio.gather(heartbeat_task, return_exceptions=True)
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_pending_cognition_admission_is_crash_safe_and_attempt_neutral(
    tmp_path,
):
    """Recovery distinguishes an unstarted Hold claim from a begun attempt."""

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "pending-cognition-admission.db", "did:agent:pending-admission"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="provider.message",
        agent_id=agent.did,
        max_attempts=1,
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        accepted = await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did),
            source_event_id="provider:pending-admission",
        )
        claimed = await dispatcher.claim_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=accepted.signal_id,
            executor_id=dispatcher._durable_delivery_owner,
        )
        assert claimed is not None
        assert claimed.attempts == 1
        assert claimed.last_error == "cognition admission pending"

        # A live claimant still owns this admission. Its ordinary heartbeat
        # must not steal the lease in the small window between claim and the
        # final Hold decision.
        await dispatcher._heartbeat_runtime_owner()
        [still_live] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert still_live.status == LEASED
        assert still_live.attempts == 1

        # This is the repair path after that claimant exits because a Hold
        # rollback was cancelled or its first backend write failed. The
        # persisted pre-execution phase is the evidence; no exception path is
        # required once the local task is gone.
        dispatcher._pending_cognition_admissions.clear()
        await dispatcher._heartbeat_runtime_owner()
        [repaired] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert repaired.status == RETRY
        assert repaired.attempts == 0
        assert repaired.last_error == "hold_deferred"

        begun = await dispatcher.claim_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=accepted.signal_id,
            executor_id=dispatcher._durable_delivery_owner,
        )
        assert begun is not None and begun.attempts == 1
        await dispatcher._begin_durable_cognition_execution(begun)
        [begun_row] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert begun_row.last_error is None

        # Once the phase marker is cleared, ordinary at-least-once recovery
        # keeps the spent attempt and respects max_attempts=1.
        if dispatcher._runtime_owner_heartbeat_timer is not None:
            dispatcher._runtime_owner_heartbeat_timer.cancel()
            dispatcher._runtime_owner_heartbeat_timer = None
        stale_at = datetime.now(timezone.utc) - timedelta(minutes=3)
        await backend.execute(
            "UPDATE durable_signal_runtime_owners SET heartbeat_at = ?, "
            "stopped_at = ? WHERE agent_id = ? AND owner_id = ?",
            (
                dispatcher._durable_store.to_timestamp_param(stale_at),
                dispatcher._durable_store.to_timestamp_param(stale_at),
                agent.did,
                dispatcher._durable_delivery_owner,
            ),
        )
        assert await dispatcher._durable_store.recover_abandoned_leases(
            agent_id=agent.did,
            recovering_owner_id="dispatcher:replacement",
            stale_before=datetime.now(timezone.utc),
        ) == 1
        [failed] = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert failed.status == FAILED
        assert failed.attempts == 1
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_heartbeat_recovery_restarts_quick_restart_cognition_drainer(
    tmp_path,
):
    """A fresh crashed lease runs after staleness without unrelated ingress."""

    path = tmp_path / "pending-admission-quick-restart.db"
    did = "did:agent:pending-admission-restart"
    backend_a, agent_a, dispatcher_a = await _channel_dispatcher(path, did)
    backend_b, agent_b, dispatcher_b = await _channel_dispatcher(path, did)
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=1,
    )
    admission_blocked = asyncio.Event()
    abandon_old_process = asyncio.Event()
    original_begin = dispatcher_a._begin_durable_cognition_execution

    async def pause_before_begin(delivery):
        admission_blocked.set()
        await abandon_old_process.wait()
        await original_begin(delivery)

    dispatcher_a._begin_durable_cognition_execution = pause_before_begin
    agent_a.process_input = AsyncMock(return_value="old process must not run")
    agent_b.process_input = AsyncMock(return_value="recovered")
    handle = None
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        handle = await dispatcher_a.enqueue_durable_cognition(
            _channel_signal(did, "quick restart"),
            source_event_id="telegram:update:pending-admission-restart",
            consumer_id=consumer.consumer_id,
        )
        assert (
            await handle.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        await asyncio.wait_for(admission_blocked.wait(), timeout=1)
        if dispatcher_a._runtime_owner_heartbeat_timer is not None:
            dispatcher_a._runtime_owner_heartbeat_timer.cancel()
            dispatcher_a._runtime_owner_heartbeat_timer = None

        # Immediate restart preserves the fresh old owner and its LEASED row.
        await dispatcher_b.register_durable_consumer(consumer)
        await dispatcher_b.start_durable_cognition_consumer(consumer.consumer_id)
        await asyncio.sleep(0)
        [fresh] = await dispatcher_b.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert fresh.status == LEASED
        assert fresh.attempts == 1
        assert dispatcher_b._durable_cognition_drain_timers == {}

        # When that owner later becomes stale, the ordinary heartbeat both
        # restores the unspent attempt and wakes the already-started drainer.
        stale_at = datetime.now(timezone.utc) - timedelta(minutes=3)
        await backend_b.execute(
            "UPDATE durable_signal_runtime_owners SET heartbeat_at = ? "
            "WHERE agent_id = ? AND owner_id = ?",
            (
                dispatcher_b._durable_store.to_timestamp_param(stale_at),
                did,
                dispatcher_a._durable_delivery_owner,
            ),
        )
        await dispatcher_b._heartbeat_runtime_owner()
        for _ in range(100):
            [recovered] = await dispatcher_b.list_durable_deliveries(
                consumer_id=consumer.consumer_id
            )
            if recovered.status == ACKNOWLEDGED:
                break
            await asyncio.sleep(0.01)
        assert recovered.status == ACKNOWLEDGED
        assert recovered.attempts == 1
        agent_b.process_input.assert_awaited_once()
        agent_a.process_input.assert_not_awaited()
    finally:
        abandon_old_process.set()
        if handle is not None:
            await asyncio.gather(handle.task, return_exceptions=True)
        await dispatcher_a.shutdown_durable_delivery()
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_a, agent_a)
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_malformed_telegram_terminal_is_durable_without_cognition(tmp_path):
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "terminal-ingress.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_TERMINAL_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_TERMINAL_MARKER}={DURABLE_TERMINAL_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    signal = _channel_signal(agent.did, "malformed")
    signal.payload.pop(DURABLE_COGNITION_MARKER)
    signal.payload[DURABLE_TERMINAL_MARKER] = DURABLE_TERMINAL_MARKER_VALUE
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_terminal(
            signal,
            source_event_id="telegram:update:malformed",
            consumer_id=consumer.consumer_id,
        )
        assert (
            await handle.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.TERMINAL
        assert (await handle.wait()).status is Status.OK
        delivery = (await dispatcher.list_durable_deliveries())[0]
        assert delivery.status == TERMINAL_ACKABLE
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_live_cognition_nack_is_drained_without_provider_redelivery(tmp_path):
    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "live-nack-drain.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}={DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    attempts = 0
    recovered = asyncio.Event()

    async def fail_once_then_recover(_prompt: str):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("first cognition attempt failed")
        recovered.set()

    agent.process_input = fail_once_then_recover
    try:
        await dispatcher.register_durable_consumer(consumer)
        await dispatcher.start_durable_cognition_consumer(consumer.consumer_id)
        initial = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "live-nack"),
            source_event_id="telegram:update:live-nack",
            consumer_id=consumer.consumer_id,
        )
        assert (
            await initial.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.COMMITTED
        assert (await initial.wait()).status is Status.FAILED
        try:
            await asyncio.wait_for(recovered.wait(), timeout=1)
        except TimeoutError:
            delivery = (await dispatcher.list_durable_deliveries())[0]
            raise AssertionError(
                "durable cognition retry was not drained: "
                f"status={delivery.status} attempts={delivery.attempts} "
                f"next_attempt_at={delivery.next_attempt_at} "
                f"error={delivery.last_error!r}"
            )
        deadline = time.monotonic() + 1
        while True:
            delivery = (await dispatcher.list_durable_deliveries())[0]
            if delivery.status == ACKNOWLEDGED or time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.01)
        assert delivery.status == ACKNOWLEDGED
        assert delivery.attempts == 2
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_two_executors_cannot_claim_the_same_delivery(tmp_path):
    path = tmp_path / "claim-race.db"
    backend_a, agent_a, dispatcher_a = await _dispatcher(path, "did:agent:one")
    backend_b, agent_b, dispatcher_b = await _dispatcher(path, "did:agent:one")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait",
        source="provider.message",
        agent_id=agent_a.did,
    )
    await dispatcher_a.register_durable_consumer(consumer)
    await dispatcher_b.register_durable_consumer(consumer)
    assert (await dispatcher_a.dispatch_signal(
        _signal(agent_id=agent_a.did), source_event_id="provider-evt-1"
    )).status is Status.OK

    first, second = await asyncio.gather(
        dispatcher_a.claim_durable_delivery(
            consumer_id="workflow-wait", executor_id="executor-a"
        ),
        dispatcher_b.claim_durable_delivery(
            consumer_id="workflow-wait", executor_id="executor-b"
        ),
    )
    claimed = [delivery for delivery in (first, second) if delivery is not None]
    assert len(claimed) == 1
    assert claimed[0].status == LEASED
    await _close(backend_a, agent_a)
    await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_volatile_sidecar_is_installed_before_commit_and_reserved_from_peer(tmp_path):
    """A peer cannot steal a just-committed marker before its owner claims raw data."""
    from kestrel_sovereign.privacy import get_privacy_preset

    path = tmp_path / "volatile-commit-boundary.db"
    backend_a, agent_a, dispatcher_a = await _dispatcher(path, "did:agent:one")
    backend_b, agent_b, dispatcher_b = await _dispatcher(path, "did:agent:one")
    agent_a.privacy_config = get_privacy_preset("ephemeral")
    agent_b.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait",
        source="provider.message",
        agent_id=agent_a.did,
        lease_seconds=1,
    )
    secret = "commit-boundary-customer@example.com"
    await dispatcher_a.register_durable_consumer(consumer)
    await dispatcher_b.register_durable_consumer(consumer)

    original_transaction = backend_a.transaction
    commit_boundary = asyncio.Event()
    release_commit = asyncio.Event()

    @asynccontextmanager
    async def pause_after_sidecar_before_commit():
        async with original_transaction():
            yield
            # ``persist_signal`` has returned from its before-commit callback,
            # but the event row is not visible to the peer connection yet.
            commit_boundary.set()
            await release_commit.wait()

    backend_a.transaction = pause_after_sidecar_before_commit

    peer_ready = asyncio.Event()
    allow_peer_claim = asyncio.Event()
    original_peer_fetch_one = backend_b.fetch_one

    async def pause_peer_after_consumer_read(query, params=()):
        row = await original_peer_fetch_one(query, params)
        if (
            "FROM durable_signal_consumers" in query
            and "consumer_id" in query
        ):
            peer_ready.set()
            await allow_peer_claim.wait()
        return row

    backend_b.fetch_one = pause_peer_after_consumer_read
    try:
        dispatch_task = asyncio.create_task(
            dispatcher_a.dispatch_signal(
                _signal(agent_id=agent_a.did, message=secret),
                source_event_id="volatile-commit-boundary",
            )
        )
        await asyncio.wait_for(commit_boundary.wait(), timeout=2)
        assert len(dispatcher_a._transient_durable_handoffs) == 1

        # The old implementation would have published a one-second lease that
        # expired while this transaction remained uncommitted. The reservation
        # carries no lease deadline here, so a pause longer than that duration
        # cannot make the post-commit owner activation stale.
        await asyncio.sleep(1.1)

        peer_claim_task = asyncio.create_task(
            dispatcher_b.claim_durable_delivery(
                consumer_id=consumer.consumer_id, executor_id="peer-worker"
            )
        )
        await asyncio.wait_for(peer_ready.wait(), timeout=2)
        assert not peer_claim_task.done()

        # Force the peer's actual lease attempt to run only after the emitting
        # transaction commits.  The row is already leased to dispatcher A, so
        # worker B must not see a claimable marker-only delivery.
        release_commit.set()
        assert (await dispatch_task).status is Status.OK
        allow_peer_claim.set()
        assert await peer_claim_task is None

        owned = await dispatcher_a.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="owner-worker"
        )
        assert owned is not None
        assert owned.event.payload == {"message": secret, "workflow": "wf-1"}
        durable_event = await backend_a.fetch_one(
            "SELECT payload FROM durable_signal_events WHERE event_id = ?",
            (owned.event_id,),
        )
        durable_delivery = await backend_a.fetch_one(
            "SELECT lease_owner, lease_token FROM durable_signal_deliveries "
            "WHERE delivery_id = ?",
            (owned.delivery_id,),
        )
        assert durable_event is not None and secret not in durable_event[0]
        assert durable_delivery is not None and secret not in repr(durable_delivery)
    finally:
        backend_a.transaction = original_transaction
        backend_b.fetch_one = original_peer_fetch_one
        await dispatcher_a.shutdown_durable_delivery()
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_a, agent_a)
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_concurrent_local_initial_claims_preserve_the_winner_payload(tmp_path):
    """A losing local reservation transfer cannot erase the winner's sidecar."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "volatile-local-claim-race.db", "did:agent:one"
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    transferred = asyncio.Event()
    allow_winner_return = asyncio.Event()
    original_claim_initial = dispatcher._durable_store.claim_initial_delivery

    async def pause_successful_transfer(**kwargs):
        delivery = await original_claim_initial(**kwargs)
        if delivery is not None:
            transferred.set()
            await allow_winner_return.wait()
        return delivery

    try:
        await dispatcher.register_durable_consumer(consumer)
        secret = "local-claim-race-customer@example.com"
        assert (
            await dispatcher.dispatch_signal(
                _signal(agent_id=agent.did, message=secret),
                source_event_id="volatile-local-claim-race",
            )
        ).status is Status.OK
        dispatcher._durable_store.claim_initial_delivery = pause_successful_transfer

        winner_task = asyncio.create_task(
            dispatcher.claim_durable_delivery(
                consumer_id=consumer.consumer_id, executor_id="worker-a"
            )
        )
        await asyncio.wait_for(transferred.wait(), timeout=2)

        loser_task = asyncio.create_task(
            dispatcher.claim_durable_delivery(
                consumer_id=consumer.consumer_id, executor_id="worker-b"
            )
        )
        # The second claimant has made its ordinary durable poll, but cannot
        # reach the initial transfer while the first owns the local handoff.
        await asyncio.sleep(0)
        assert not loser_task.done()
        assert len(dispatcher._transient_durable_handoffs) == 1

        allow_winner_return.set()
        winner = await winner_task
        loser = await loser_task
        assert winner is not None
        assert winner.event.payload == {"message": secret, "workflow": "wf-1"}
        assert loser is None
    finally:
        dispatcher._durable_store.claim_initial_delivery = original_claim_initial
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_initial_reservation_starts_after_sqlite_handoff_contention(tmp_path):
    """A blocked writer cannot commit an initial lease that has already expired."""
    from kestrel_sovereign.privacy import get_privacy_preset

    path = tmp_path / "volatile-reservation-contention.db"
    backend, agent, dispatcher = await _dispatcher(path, "did:agent:one")
    peer_backend = SQLiteBackend(str(path))
    await peer_backend.connect()
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait",
        source="provider.message",
        agent_id=agent.did,
        lease_seconds=1,
    )
    writer_acquired = asyncio.Event()
    release_writer = asyncio.Event()

    async def hold_sqlite_writer() -> None:
        async with peer_backend.transaction():
            # This is the same no-op write DurableSignalStore uses to acquire
            # its cross-connection SQLite handoff lock.
            await peer_backend.execute("DELETE FROM durable_signal_consumers WHERE 0")
            writer_acquired.set()
            await release_writer.wait()

    holder = None
    try:
        await dispatcher.register_durable_consumer(consumer)
        holder = asyncio.create_task(hold_sqlite_writer())
        await asyncio.wait_for(writer_acquired.wait(), timeout=2)
        dispatch_task = asyncio.create_task(
            dispatcher.dispatch_signal(
                _signal(
                    agent_id=agent.did,
                    message="contended-reservation-customer@example.com",
                ),
                source_event_id="volatile-reservation-contention",
            )
        )
        # The old method-entry timestamp would now be more than a full lease
        # old before it could acquire the handoff writer lock.
        await asyncio.sleep(1.1)
        release_writer.set()
        await holder
        assert (await dispatch_task).status is Status.OK

        owned = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="owner-worker"
        )
        assert owned is not None
        assert owned.event.payload == {
            "message": "contended-reservation-customer@example.com",
            "workflow": "wf-1",
        }
    finally:
        release_writer.set()
        if holder is not None:
            await asyncio.gather(holder, return_exceptions=True)
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)
        await peer_backend.close()


@pytest.mark.asyncio
async def test_notify_resume_expires_and_reschedules_volatile_handoffs(tmp_path):
    """Host resume reconciles sidecars against UTC, not frozen monotonic timers."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "volatile-resume-reconciliation.db", "did:agent:one"
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        for event_id, message in (
            ("resume-expired", "expired-on-resume@example.com"),
            ("resume-live", "live-on-resume@example.com"),
        ):
            assert (
                await dispatcher.dispatch_signal(
                    _signal(agent_id=agent.did, message=message),
                    source_event_id=event_id,
                )
            ).status is Status.OK

        expired = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="worker-expired"
        )
        live = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="worker-live"
        )
        assert expired is not None and live is not None
        expired_handoff = dispatcher._transient_durable_handoffs[expired.delivery_id]
        live_handoff = dispatcher._transient_durable_handoffs[live.delivery_id]
        expired_handoff.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        live_handoff.expires_at = datetime.now(timezone.utc) + timedelta(seconds=30)
        prior_live_timer = dispatcher._transient_durable_handoff_timers[live.delivery_id]

        dispatcher.notify_resume(3600.0)

        assert expired.delivery_id not in dispatcher._transient_durable_handoffs
        assert live.delivery_id in dispatcher._transient_durable_handoffs
        assert prior_live_timer.cancelled()
        assert (
            dispatcher._transient_durable_handoff_timers[live.delivery_id]
            is not prior_live_timer
        )
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_volatile_sidecars_are_discarded_when_the_event_transaction_rolls_back(tmp_path):
    """Pre-commit sidecars cannot survive a failed event transaction."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _dispatcher(tmp_path / "volatile-rollback.db", "did:agent:one")
    agent.privacy_config = get_privacy_preset("ephemeral")
    await dispatcher.register_durable_consumer(
        DurableConsumerRegistration(
            consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
        )
    )
    original_transaction = backend.transaction

    @asynccontextmanager
    async def rollback_after_before_commit():
        async with original_transaction():
            yield
            # This runs after the store invokes its pre-commit sidecar hook.
            raise RuntimeError("force durable event rollback")

    backend.transaction = rollback_after_before_commit
    try:
        result = await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did, message="rollback-secret@example.com"),
            source_event_id="volatile-rollback",
        )
        assert result.status is Status.FAILED
        assert dispatcher._transient_durable_handoffs == {}
        assert await backend.fetch_one(
            "SELECT event_id FROM durable_signal_events WHERE agent_id = ?",
            (agent.did,),
        ) is None
    finally:
        backend.transaction = original_transaction
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_graceful_shutdown_requeues_unactivated_volatile_reservation_as_marker(
    tmp_path,
):
    """Shutdown drops raw state before releasing its own reservation to retry."""
    from kestrel_sovereign.privacy import get_privacy_preset
    from kestrel_sovereign.signals.dispatcher import _TransientDurableHandoff

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "volatile-graceful-shutdown.db", "did:agent:one"
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    secret = "graceful-shutdown-customer@example.com"
    try:
        await dispatcher.register_durable_consumer(consumer)
        marker_event = _signal(agent_id=agent.did)
        marker_event.payload = {"_privacy_gated": "none"}
        persisted = await dispatcher._durable_store.persist_signal(
            marker_event,
            agent_id=agent.did,
            source_event_id="volatile-graceful-shutdown",
            retention_days=7,
            transient_selector_payload={"workflow": "wf-1", "message": secret},
            initial_lease_owner=dispatcher._durable_delivery_owner,
        )
        reservation = persisted.initial_reservations[0]
        retention_until = persisted.retention_until
        assert retention_until is not None
        dispatcher._transient_durable_handoffs[reservation.delivery_id] = (
            _TransientDurableHandoff(
                payload={"workflow": "wf-1", "message": secret},
                consumer_id=consumer.consumer_id,
                created_at=reservation.created_at,
                retention_until=retention_until,
                expires_at=retention_until,
                initial_lease_token=reservation.reservation_token,
            )
        )

        await dispatcher.shutdown_durable_delivery()

        assert dispatcher._transient_durable_handoffs == {}
        released = await dispatcher._durable_store.get_delivery(
            agent_id=agent.did,
            consumer_id=consumer.consumer_id,
            delivery_id=reservation.delivery_id,
        )
        assert released is not None
        assert released.status == RETRY
        replay = await dispatcher._durable_store.claim_delivery(
            agent_id=agent.did,
            consumer_id=consumer.consumer_id,
            executor_id="restart-worker",
        )
        assert replay is not None
        assert replay.event.payload == {"_privacy_gated": "none"}
        assert secret not in json.dumps(replay.event.payload)
    finally:
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_phase", ("before_update", "after_update"))
async def test_committed_initial_activation_failure_requeues_only_marker_and_drops_sidecar(
    tmp_path, failure_phase
):
    """A committed event cannot strand its raw sidecar when activation fails.

    The after-update case simulates the activation's conditional UPDATE
    committing before the following delivery readback fails.  That row is
    briefly ``LEASED`` to its initial owner/token and must still be released
    as marker-only retry work.
    """
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / f"volatile-activation-{failure_phase}.db", "did:agent:one"
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    secret = f"activation-{failure_phase}-customer@example.com"
    original_activate = dispatcher._durable_store.activate_initial_delivery
    original_readback = dispatcher._durable_store._delivery_for_lease_locked
    try:
        await dispatcher.register_durable_consumer(consumer)
        if failure_phase == "before_update":

            async def fail_before_activation(**_kwargs):
                raise RuntimeError("injected activation write failure")

            dispatcher._durable_store.activate_initial_delivery = fail_before_activation
        else:

            async def fail_after_activation_update(**_kwargs):
                raise RuntimeError("injected activation readback failure")

            dispatcher._durable_store._delivery_for_lease_locked = (
                fail_after_activation_update
            )

        result = await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did, message=secret),
            source_event_id=f"volatile-activation-{failure_phase}",
        )
        assert result.status is Status.FAILED
        assert "activation failed after commit" in (result.error or "")
        assert dispatcher._transient_durable_handoffs == {}

        stored = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert len(stored) == 1
        assert stored[0].status == RETRY
        assert stored[0].lease_owner is None
        assert stored[0].lease_token is None
        assert stored[0].lease_expires_at is None

        # The injected readback fault is specific to activation; restore the
        # normal store read path before asserting ordinary marker replay.
        dispatcher._durable_store._delivery_for_lease_locked = original_readback
        replay = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="recovery-worker"
        )
        assert replay is not None
        assert replay.event.payload == {"_privacy_gated": "none"}
        assert secret not in json.dumps(replay.event.payload)
    finally:
        dispatcher._durable_store.activate_initial_delivery = original_activate
        dispatcher._durable_store._delivery_for_lease_locked = original_readback
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


class _PostCommitAbort(BaseException):
    """Deliberate non-``Exception`` failure for cancellation-safety coverage."""


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ("persist", "activate-first", "activate-second"))
@pytest.mark.parametrize("failure_kind", ("cancelled", "base-exception"))
async def test_post_commit_reservation_repair_survives_every_await_boundary_and_repeated_cancellation(
    tmp_path, boundary, failure_kind
):
    """Committed volatile work is marker-only after every activation boundary.

    The persistence boundary is the awkward one: the store's transaction can
    commit after its before-commit callback installs raw sidecars, then its
    caller can be cancelled before it receives ``DurableEventPersistence``.
    The two activation boundaries cover a partially activated multi-consumer
    batch.  In every case, a second and third cancellation land while the
    shielded repair task is awaiting its first durable release.
    """
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / f"post-commit-{boundary}-{failure_kind}.db", "did:agent:one"
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumers = (
        DurableConsumerRegistration(
            consumer_id="workflow-wait-a",
            source="provider.message",
            agent_id=agent.did,
        ),
        DurableConsumerRegistration(
            consumer_id="workflow-wait-b",
            source="provider.message",
            agent_id=agent.did,
        ),
    )
    original_persist = dispatcher._durable_store.persist_signal
    original_activate = dispatcher._durable_store.activate_initial_delivery
    original_abandon = dispatcher._durable_store.abandon_initial_reservation
    dispatch_task = None
    activation_count = 0
    repeated_cancellation_injected = False

    async def _raise_at_boundary() -> None:
        if failure_kind == "cancelled":
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
        raise _PostCommitAbort(f"injected after committed {boundary} await")

    async def cancel_after_persist(*args, **kwargs):
        persistence = await original_persist(*args, **kwargs)
        if boundary == "persist" and persistence.created:
            await _raise_at_boundary()
        return persistence

    async def cancel_after_activation(**kwargs):
        nonlocal activation_count
        delivery = await original_activate(**kwargs)
        activation_count += 1
        if boundary == f"activate-{'first' if activation_count == 1 else 'second'}":
            await _raise_at_boundary()
        return delivery

    async def cancel_dispatch_again_during_repair(**kwargs):
        nonlocal repeated_cancellation_injected
        if not repeated_cancellation_injected:
            assert dispatch_task is not None
            repeated_cancellation_injected = True
            dispatch_task.cancel()
            dispatch_task.cancel()
        return await original_abandon(**kwargs)

    dispatcher._durable_store.persist_signal = cancel_after_persist
    dispatcher._durable_store.activate_initial_delivery = cancel_after_activation
    dispatcher._durable_store.abandon_initial_reservation = (
        cancel_dispatch_again_during_repair
    )
    try:
        for consumer in consumers:
            await dispatcher.register_durable_consumer(consumer)

        dispatch_task = asyncio.create_task(
            dispatcher.dispatch_signal(
                _signal(
                    agent_id=agent.did,
                    message=f"{boundary}-{failure_kind}-customer@example.com",
                ),
                source_event_id=f"post-commit-{boundary}-{failure_kind}",
            )
        )
        expected_error = (
            asyncio.CancelledError
            if failure_kind == "cancelled"
            else _PostCommitAbort
        )
        with pytest.raises(expected_error):
            await dispatch_task

        assert repeated_cancellation_injected
        assert dispatcher._transient_durable_handoffs == {}
        assert dispatcher._transient_durable_handoff_timers == {}
        deliveries = await dispatcher.list_durable_deliveries()
        assert len(deliveries) == 2
        assert all(delivery.status == RETRY for delivery in deliveries)
        assert all(delivery.lease_owner is None for delivery in deliveries)
        assert all(delivery.lease_token is None for delivery in deliveries)
        assert all(delivery.lease_expires_at is None for delivery in deliveries)

        # A normal shutdown must still synchronously stop the runtime owner;
        # the cancellation path cannot leak a live liveness record behind it.
        dispatcher._durable_store.persist_signal = original_persist
        dispatcher._durable_store.activate_initial_delivery = original_activate
        dispatcher._durable_store.abandon_initial_reservation = original_abandon
        await dispatcher.shutdown_durable_delivery()
        owner = await backend.fetch_one(
            "SELECT stopped_at FROM durable_signal_runtime_owners "
            "WHERE agent_id = ? AND owner_id = ?",
            (agent.did, dispatcher._durable_delivery_owner),
        )
        assert owner is not None and owner[0] is not None
        assert dispatcher._durable_runtime_owner_registered is False
    finally:
        dispatcher._durable_store.persist_signal = original_persist
        dispatcher._durable_store.activate_initial_delivery = original_activate
        dispatcher._durable_store.abandon_initial_reservation = original_abandon
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ("cancelled", "base-exception"))
async def test_real_sqlite_commit_boundary_repairs_ambiguous_persistence_outcome(
    tmp_path, failure_kind
):
    """A driver commit that succeeds before it raises cannot strand a row.

    This drives the production SQLite transaction implementation rather than
    wrapping ``persist_signal`` after it returns.  The patched ``commit``
    finishes the aiosqlite worker operation, then injects cancellation (or a
    non-``Exception`` failure) while the backend context manager is still
    unwinding.  ``DurableSignalStore`` consequently invokes ``on_rollback``
    despite the event being visible; the dispatcher must retain and repair the
    owner/token capability instead of trusting that callback as proof of a
    rollback.
    """
    from kestrel_sovereign.execution_custody import ExecutionCommitOutcomeError
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / f"sqlite-commit-boundary-{failure_kind}.db", "did:agent:one"
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    connection = backend._connection
    assert connection is not None
    original_commit = connection.commit
    original_persist = dispatcher._durable_store.persist_signal
    persistence_in_flight = False

    async def fail_after_committed_sqlite_write():
        await original_commit()
        if persistence_in_flight:
            if failure_kind == "cancelled":
                task = asyncio.current_task()
                assert task is not None
                task.cancel()
                await asyncio.sleep(0)
            raise _PostCommitAbort("injected after SQLite commit completed")

    async def persist_with_armed_commit(*args, **kwargs):
        nonlocal persistence_in_flight
        persistence_in_flight = True
        try:
            return await original_persist(*args, **kwargs)
        finally:
            persistence_in_flight = False

    try:
        await dispatcher.register_durable_consumer(consumer)
        connection.commit = fail_after_committed_sqlite_write
        dispatcher._durable_store.persist_signal = persist_with_armed_commit

        expected = (
            asyncio.CancelledError
            if failure_kind == "cancelled"
            else _PostCommitAbort
        )
        with pytest.raises(ExecutionCommitOutcomeError) as receipt:
            await dispatcher.dispatch_signal(
                _signal(
                    agent_id=agent.did,
                    message=f"sqlite-commit-{failure_kind}@example.com",
                ),
                source_event_id=f"sqlite-commit-boundary-{failure_kind}",
            )
        assert receipt.value.commit_outcome == "unknown"
        assert isinstance(receipt.value.__cause__, expected)

        # The repair is awaited before the original error/cancellation escapes:
        # no raw sidecar and no initial reservation can outlive this boundary.
        assert dispatcher._transient_durable_handoffs == {}
        assert dispatcher._transient_durable_handoff_timers == {}
        connection.commit = original_commit
        dispatcher._durable_store.persist_signal = original_persist
        deliveries = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id
        )
        assert len(deliveries) == 1
        delivery = deliveries[0]
        assert delivery.status == RETRY
        assert delivery.lease_owner is None
        assert delivery.lease_token is None
        assert delivery.lease_expires_at is None
    finally:
        connection.commit = original_commit
        dispatcher._durable_store.persist_signal = original_persist
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_heartbeat_recovers_reservation_that_becomes_stale_after_restart(tmp_path):
    """A fresh crash is retried after its owner becomes stale, without restart.

    The first recovery pass deliberately leaves the just-crashed owner's
    reservation alone.  The restarted dispatcher must sweep it on a later
    owner heartbeat; generic delivery claims continue to ignore the reserved
    row until that owner-aware recovery makes it marker-only retry work.
    """
    path = tmp_path / "volatile-recovery-after-stale.db"
    backend = SQLiteBackend(str(path))
    await backend.connect()
    log_store = SignalLogStore(backend)
    await log_store.initialize()
    crashed_store = DurableSignalStore(backend)
    await crashed_store.initialize()
    agent = _Agent("did:agent:one")
    registry = SourceRegistry()
    registry.register(_registration(agent))
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=log_store,
        durable_store=DurableSignalStore(backend),
        runtime_owner_stale_after=timedelta(minutes=2),
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    # Recovery is intentionally restricted to the dispatcher ownership
    # namespace. A public executor lease must never be inferred stale merely
    # because it lacks a runtime-owner heartbeat.
    crashed_owner = "dispatcher:crashed-owner"
    try:
        await crashed_store.register_consumer(consumer)
        await crashed_store.register_runtime_owner(
            agent_id=agent.did, owner_id=crashed_owner
        )
        marker_event = _signal(agent_id=agent.did)
        marker_event.payload = {"_privacy_gated": "none"}
        persisted = await crashed_store.persist_signal(
            marker_event,
            agent_id=agent.did,
            source_event_id="fresh-crash-before-activation",
            retention_days=7,
            initial_lease_owner=crashed_owner,
        )
        reservation = persisted.initial_reservations[0]

        # This is the immediate restart: the old heartbeat is still fresh, so
        # startup recovery correctly preserves the unactivated reservation.
        await dispatcher.initialize_durable_delivery()
        initial = await crashed_store.get_delivery(
            agent_id=agent.did,
            consumer_id=consumer.consumer_id,
            delivery_id=reservation.delivery_id,
        )
        assert initial is not None and initial.status == "initial_reserved"
        assert await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="before-stale"
        ) is None

        # No second dispatcher restart occurs. Advance the crashed owner's
        # persisted liveness past the threshold, then drive the same coroutine
        # the scheduled heartbeat invokes. This avoids a wall-clock sleep while
        # exercising recovery after the initially-fresh startup pass.
        stale_at = datetime.now(timezone.utc) - timedelta(minutes=3)
        await backend.execute(
            "UPDATE durable_signal_runtime_owners SET heartbeat_at = ? "
            "WHERE agent_id = ? AND owner_id = ?",
            (
                crashed_store.to_timestamp_param(stale_at),
                agent.did,
                crashed_owner,
            ),
        )
        await dispatcher._heartbeat_runtime_owner()
        recovered = await crashed_store.get_delivery(
            agent_id=agent.did,
            consumer_id=consumer.consumer_id,
            delivery_id=reservation.delivery_id,
        )
        assert recovered is not None and recovered.status == RETRY
        replay = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="after-stale"
        )
        assert replay is not None
        assert replay.event.payload == {"_privacy_gated": "none"}
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_runtime_owner_heartbeat_failure_keeps_a_bounded_future_retry(tmp_path):
    """A transient owner-heartbeat exception cannot silently abandon liveness."""
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "owner-heartbeat-retry.db", "did:agent:one"
    )
    original = dispatcher._durable_store.retain_unretired_runtime_owner
    attempts = 0

    async def fail_once(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary durable store outage")
        return await original(*args, **kwargs)

    dispatcher._durable_store.retain_unretired_runtime_owner = fail_once
    try:
        dispatcher._start_runtime_owner_heartbeat()
        task = dispatcher._runtime_owner_heartbeat_task
        assert task is not None
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)

        retry_timer = dispatcher._runtime_owner_heartbeat_timer
        assert attempts == 1
        assert dispatcher._runtime_owner_heartbeat_failures == 1
        assert retry_timer is not None and not retry_timer.cancelled()
        # The retry is deliberately bounded below the normal stale-owner
        # cadence, so a storage outage is observable without a hot loop.
        assert 0 < retry_timer.when() - asyncio.get_running_loop().time() <= (
            dispatcher._runtime_owner_stale_after.total_seconds() / 3
        )
    finally:
        dispatcher._durable_store.retain_unretired_runtime_owner = original
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_recovery_never_steals_a_public_executor_lease(tmp_path):
    """Only proven stale managed dispatcher owners are recovery candidates."""
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "public-executor-lease.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        assert (
            await dispatcher.dispatch_signal(
                _signal(agent_id=agent.did), source_event_id="public-executor-lease"
            )
        ).status is Status.OK
        claimed = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="public-executor:external-worker",
        )
        assert claimed is not None and claimed.status == LEASED

        released = await dispatcher._durable_store.recover_abandoned_leases(
            agent_id=agent.did,
            recovering_owner_id=dispatcher._durable_delivery_owner,
            stale_before=datetime.now(timezone.utc) + timedelta(days=1),
        )
        assert released == 0
        still_owned = await dispatcher.get_durable_delivery_for_event(
            consumer_id=consumer.consumer_id, event_id=claimed.event.event_id
        )
        assert still_owned is not None
        assert still_owned.status == LEASED
        assert still_owned.lease_owner == "public-executor:external-worker"
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_partial_durable_init_marks_registered_owner_stopped_on_teardown(tmp_path):
    """Recovery failure after registration cannot leak a live owner record."""
    backend = SQLiteBackend(str(tmp_path / "partial-owner-init.db"))
    await backend.connect()
    log_store = SignalLogStore(backend)
    await log_store.initialize()
    agent = _Agent("did:agent:one")
    registry = SourceRegistry()
    registry.register(_registration(agent))
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=log_store,
    )
    original_recovery = dispatcher._durable_store.recover_abandoned_initial_reservations

    async def fail_startup_recovery(**_kwargs):
        raise RuntimeError("injected startup recovery failure")

    dispatcher._durable_store.recover_abandoned_initial_reservations = (
        fail_startup_recovery
    )
    try:
        with pytest.raises(RuntimeError, match="injected startup recovery failure"):
            await dispatcher.initialize_durable_delivery()
        assert dispatcher._durable_initialized is False
        assert dispatcher._durable_runtime_owner_registered is True

        await dispatcher.shutdown_durable_delivery()

        owner = await backend.fetch_one(
            "SELECT stopped_at FROM durable_signal_runtime_owners "
            "WHERE agent_id = ? AND owner_id = ?",
            (agent.did, dispatcher._durable_delivery_owner),
        )
        assert owner is not None and owner[0] is not None
        assert dispatcher._durable_runtime_owner_registered is False
    finally:
        dispatcher._durable_store.recover_abandoned_initial_reservations = (
            original_recovery
        )
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_expired_volatile_reservation_replays_only_the_durable_marker_after_restart(tmp_path):
    """A crashed initial owner yields marker-only replay once its lease expires."""
    from kestrel_sovereign.privacy import get_privacy_preset

    path = tmp_path / "volatile-expired-restart.db"
    backend_a, agent_a, dispatcher_a = await _dispatcher(path, "did:agent:one")
    agent_a.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait",
        source="provider.message",
        agent_id=agent_a.did,
        lease_seconds=1,
    )
    secret = "expired-owner-customer@example.com"
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        assert (await dispatcher_a.dispatch_signal(
            _signal(agent_id=agent_a.did, message=secret),
            source_event_id="volatile-expired-restart",
        )).status is Status.OK
        reserved = (await dispatcher_a.list_durable_deliveries())[0]
        assert reserved.status == LEASED
        assert reserved.lease_expires_at is not None

        # A process death drops raw state but cannot synchronously rewrite its
        # durable lease. A fresh worker must wait for that lease to expire.
        dispatcher_a.shutdown()
        completion = dispatcher_a._durable_shutdown_completion
        assert completion is not None
        await completion
        assert dispatcher_a._transient_durable_handoffs == {}
    finally:
        await _close(backend_a, agent_a)

    backend_b, agent_b, dispatcher_b = await _dispatcher(path, "did:agent:one")
    agent_b.privacy_config = get_privacy_preset("ephemeral")
    try:
        await dispatcher_b.register_durable_consumer(consumer)
        replayed = await dispatcher_b._durable_store.claim_delivery(
            agent_id=agent_b.did,
            consumer_id=consumer.consumer_id,
            executor_id="restart-worker",
            now=reserved.lease_expires_at + timedelta(microseconds=1),
        )
        assert replayed is not None
        assert replayed.event.payload == {"_privacy_gated": "none"}
        assert secret not in json.dumps(replayed.event.payload)
    finally:
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_agent_scope_is_enforced_for_registration_selection_and_ack(tmp_path):
    path = tmp_path / "tenant-scope.db"
    backend_a, agent_a, dispatcher_a = await _dispatcher(path, "did:agent:a")
    backend_b, agent_b, dispatcher_b = await _dispatcher(path, "did:agent:b")
    with pytest.raises(PermissionError):
        await dispatcher_a.register_durable_consumer(
            DurableConsumerRegistration(
                consumer_id="wrong-tenant", source="provider.message", agent_id=agent_b.did
            )
        )
    await dispatcher_a.register_durable_consumer(
        DurableConsumerRegistration(
            consumer_id="workflow-wait", source="provider.message", agent_id=agent_a.did
        )
    )
    await dispatcher_b.register_durable_consumer(
        DurableConsumerRegistration(
            consumer_id="workflow-wait", source="provider.message", agent_id=agent_b.did
        )
    )
    # A source attached to agent A cannot inject a delivery into agent B's
    # scoped ledger merely by setting a foreign target on its envelope.  The
    # dispatcher owns the durable scope; target_agent remains envelope data.
    foreign_target = await dispatcher_a.dispatch_signal(
        _signal(agent_id=agent_b.did), source_event_id="provider-evt-forged"
    )
    assert foreign_target.status is Status.OK
    assert await dispatcher_b.claim_durable_delivery(
        consumer_id="workflow-wait", executor_id="executor-b"
    ) is None
    owned = await dispatcher_a.claim_durable_delivery(
        consumer_id="workflow-wait", executor_id="executor-a"
    )
    assert owned is not None
    assert owned.event.agent_id == agent_a.did
    assert owned.event.target_agent == agent_b.did
    assert not await dispatcher_b.ack_durable_delivery(
        consumer_id="workflow-wait",
        delivery_id=owned.delivery_id,
        lease_token=owned.lease_token,
    )
    await _close(backend_a, agent_a)
    await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_deactivate_durable_consumer_terminalizes_live_work_and_survives_restart(
    tmp_path,
):
    """The dispatcher lifecycle boundary cannot leave a work item revivable."""
    path = tmp_path / "durable-consumer-deactivation.db"
    backend, agent, dispatcher = await _dispatcher(path, "did:agent:one")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    leased = None
    initial_reservation = None
    try:
        await dispatcher.register_durable_consumer(consumer)
        registered_consumer = await backend.fetch_one(
            "SELECT active, updated_at FROM durable_signal_consumers "
            "WHERE agent_id = ? AND consumer_id = ?",
            (agent.did, consumer.consumer_id),
        )
        assert registered_consumer is not None and registered_consumer[0] == 1

        pending_signal = _signal(agent_id=agent.did, message="pending")
        assert (
            await dispatcher.dispatch_signal(
                pending_signal, source_event_id="deactivation-pending"
            )
        ).status is Status.OK

        retry_signal = _signal(agent_id=agent.did, message="retry")
        assert (
            await dispatcher.dispatch_signal(
                retry_signal, source_event_id="deactivation-retry"
            )
        ).status is Status.OK
        retrying = await dispatcher.claim_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=retry_signal.id,
            executor_id="retry-worker",
        )
        assert retrying is not None
        assert (
            await dispatcher.nack_durable_delivery(
                consumer_id=consumer.consumer_id,
                delivery_id=retrying.delivery_id,
                lease_token=retrying.lease_token,
                error="retry later",
                retry_delay=timedelta(days=1),
            )
        ).status == RETRY

        leased_signal = _signal(agent_id=agent.did, message="leased")
        assert (
            await dispatcher.dispatch_signal(
                leased_signal, source_event_id="deactivation-leased"
            )
        ).status is Status.OK
        leased = await dispatcher.claim_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=leased_signal.id,
            executor_id=dispatcher._durable_delivery_owner,
        )
        assert leased is not None and leased.status == LEASED

        initial_signal = _signal(agent_id=agent.did, message="initial-reservation")
        initial = await dispatcher._durable_store.persist_signal(
            initial_signal,
            agent_id=agent.did,
            source_event_id="deactivation-initial",
            retention_days=7,
            initial_lease_owner=dispatcher._durable_delivery_owner,
        )
        initial_reservation = initial.initial_reservations[0]
        reserved = await dispatcher.get_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=initial_signal.id,
        )
        assert reserved is not None and reserved.status == INITIAL_RESERVED

        assert await dispatcher.deactivate_durable_consumer(
            consumer_id=consumer.consumer_id
        )
        deactivated_consumer = await backend.fetch_one(
            "SELECT active, updated_at FROM durable_signal_consumers "
            "WHERE agent_id = ? AND consumer_id = ?",
            (agent.did, consumer.consumer_id),
        )
        assert deactivated_consumer is not None and deactivated_consumer[0] == 0
        assert deactivated_consumer[1] != registered_consumer[1]
        # Existing inactive consumers are a successful idempotent lifecycle
        # call, while an unknown ID is distinguishable from that success.
        assert await dispatcher.deactivate_durable_consumer(
            consumer_id=consumer.consumer_id
        )
        assert not await dispatcher.deactivate_durable_consumer(
            consumer_id="missing-workflow-wait"
        )

        deliveries = await dispatcher.list_durable_deliveries(
            consumer_id=consumer.consumer_id, limit=10
        )
        assert len(deliveries) == 4
        assert {delivery.status for delivery in deliveries} == {FAILED}
        assert {
            delivery.last_error for delivery in deliveries
        } == {"durable consumer deactivated"}
        assert all(delivery.lease_token is None for delivery in deliveries)
        assert all(delivery.terminal_at is not None for delivery in deliveries)

        # The lease and initial-reservation capabilities were both invalidated
        # atomically with deactivation.  No stale completion can revive work.
        assert leased is not None
        assert not await dispatcher.ack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id=leased.delivery_id,
            lease_token=leased.lease_token,
        )
        assert await dispatcher.nack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id=leased.delivery_id,
            lease_token=leased.lease_token,
            error="stale executor",
        ) is None
        assert await dispatcher.release_durable_delivery_after_task(
            consumer_id=consumer.consumer_id,
            delivery_id=leased.delivery_id,
            lease_token=leased.lease_token,
            error="stale managed executor",
        ) is None
        assert await dispatcher.renew_durable_delivery_lease(
            consumer_id=consumer.consumer_id,
            delivery_id=leased.delivery_id,
            lease_token=leased.lease_token,
        ) is None
        assert initial_reservation is not None
        assert await dispatcher._durable_store.activate_initial_delivery(
            agent_id=agent.did,
            consumer_id=consumer.consumer_id,
            delivery_id=initial_reservation.delivery_id,
            initial_lease_owner=dispatcher._durable_delivery_owner,
            initial_lease_token=initial_reservation.reservation_token,
        ) is None

        # A post-deactivation signal still runs through normal signal routing,
        # but it cannot materialize a durable delivery for this consumer.
        assert (
            await dispatcher.dispatch_signal(
                _signal(agent_id=agent.did, message="after-deactivation"),
                source_event_id="deactivation-after",
            )
        ).status is Status.OK
        assert await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="late-worker"
        ) is None
        assert len(
            await dispatcher.list_durable_deliveries(
                consumer_id=consumer.consumer_id, limit=10
            )
        ) == 4
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)

    restarted_backend, restarted_agent, restarted = await _dispatcher(path, agent.did)
    try:
        # Claim normally performs restart backfill.  The retained inactive
        # registration makes that a no-op and leaves the terminal evidence.
        assert await restarted.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="restart-worker"
        ) is None
        restarted_deliveries = await restarted.list_durable_deliveries(
            consumer_id=consumer.consumer_id, limit=10
        )
        assert len(restarted_deliveries) == 4
        assert {delivery.status for delivery in restarted_deliveries} == {FAILED}
    finally:
        await restarted.shutdown_durable_delivery()
        await _close(restarted_backend, restarted_agent)


@pytest.mark.asyncio
async def test_deactivate_durable_consumer_cannot_cross_agent_scope(tmp_path):
    path = tmp_path / "durable-consumer-deactivation-scope.db"
    backend_a, agent_a, dispatcher_a = await _dispatcher(path, "did:agent:a")
    backend_b, agent_b, dispatcher_b = await _dispatcher(path, "did:agent:b")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent_a.did
    )
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        assert not await dispatcher_b.deactivate_durable_consumer(
            consumer_id=consumer.consumer_id
        )
        assert (
            await dispatcher_a.dispatch_signal(
                _signal(agent_id=agent_a.did), source_event_id="scope-still-active"
            )
        ).status is Status.OK
        assert await dispatcher_a.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="agent-a-worker"
        ) is not None
    finally:
        await dispatcher_a.shutdown_durable_delivery()
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_a, agent_a)
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_nack_retry_lease_expiry_terminal_failure_and_retention_are_observable(tmp_path):
    backend = SQLiteBackend(str(tmp_path / "failure-state.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:one"
    await store.register_consumer(
        DurableConsumerRegistration(
            consumer_id="workflow-wait",
            source="provider.message",
            agent_id=agent_id,
            max_attempts=2,
            lease_seconds=1,
        )
    )
    signal = _signal(agent_id=agent_id)
    await store.persist_signal(
        signal, agent_id=agent_id, source_event_id="evt-1", retention_days=1
    )
    now = datetime.now(timezone.utc)
    claimed = await store.claim_delivery(
        agent_id=agent_id, consumer_id="workflow-wait", executor_id="worker", now=now
    )
    assert claimed is not None
    retry = await store.nack_delivery(
        agent_id=agent_id,
        consumer_id="workflow-wait",
        delivery_id=claimed.delivery_id,
        lease_token=claimed.lease_token,
        error="temporary outage",
        retry_delay=timedelta(seconds=5),
        now=now,
    )
    assert retry is not None and retry.status == RETRY
    assert await store.claim_delivery(
        agent_id=agent_id,
        consumer_id="workflow-wait",
        executor_id="worker",
        now=now + timedelta(seconds=4),
    ) is None
    reclaimed = await store.claim_delivery(
        agent_id=agent_id,
        consumer_id="workflow-wait",
        executor_id="worker",
        now=now + timedelta(seconds=5),
    )
    assert reclaimed is not None and reclaimed.attempts == 2
    assert await store.claim_delivery(
        agent_id=agent_id,
        consumer_id="workflow-wait",
        executor_id="other-worker",
        now=now + timedelta(seconds=7),
    ) is None
    terminal = await store.get_delivery(
        agent_id=agent_id, consumer_id="workflow-wait", delivery_id=reclaimed.delivery_id
    )
    assert terminal is not None
    assert terminal.status == FAILED
    assert "lease expired" in terminal.last_error
    # Retention does not erase non-terminal work, but it removes retained
    # terminal history after its configured lifetime.
    assert len(await store.purge_expired(
        agent_id=agent_id, now=now + timedelta(days=2)
    )) == 1
    assert await store.list_deliveries(agent_id=agent_id) == []
    await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("exact_event_claim", (False, True), ids=("ordinary", "exact"))
async def test_implicit_claim_clock_is_sampled_after_contended_scope_handoff(
    tmp_path, exact_event_claim
):
    """A contended implicit claim gets a full lease from the serialized clock."""

    path = tmp_path / f"contended-claim-{exact_event_claim}.db"
    backend = SQLiteBackend(str(path))
    peer = SQLiteBackend(str(path))
    await backend.connect()
    await peer.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:contended"
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clock = {"now": base}
    store.now_utc = lambda: clock["now"]  # type: ignore[method-assign]
    consumer = DurableConsumerRegistration(
        consumer_id="contended-worker",
        source="provider.message",
        agent_id=agent_id,
        lease_seconds=1,
    )
    await store.register_consumer(consumer)
    persisted = await store.persist_signal(
        _signal(agent_id=agent_id),
        agent_id=agent_id,
        source_event_id="provider:contended-claim",
        retention_days=7,
    )
    entered_handoff = _observe_writer_slot_request(backend)
    writer_acquired = asyncio.Event()
    release_writer = asyncio.Event()

    async def hold_peer_writer():
        async with peer.transaction():
            await peer.execute("DELETE FROM durable_signal_consumers WHERE 0")
            writer_acquired.set()
            await release_writer.wait()

    blocker = asyncio.create_task(hold_peer_writer())
    try:
        await asyncio.wait_for(writer_acquired.wait(), timeout=1)
        if exact_event_claim:
            claim_task = asyncio.create_task(
                store.claim_delivery_for_event(
                    agent_id=agent_id,
                    consumer_id=consumer.consumer_id,
                    event_id=persisted.event_id,
                    executor_id="worker",
                )
            )
        else:
            claim_task = asyncio.create_task(
                store.claim_delivery(
                    agent_id=agent_id,
                    consumer_id=consumer.consumer_id,
                    executor_id="worker",
                )
            )
        await asyncio.wait_for(entered_handoff.wait(), timeout=1)
        # The method is now blocked at the database handoff, after its caller
        # began but before it owns the serialization point: the writer slot
        # its transaction takes at ``BEGIN IMMEDIATE`` (#4040).
        clock["now"] = base + timedelta(seconds=2)
        release_writer.set()
        claimed = await asyncio.wait_for(claim_task, timeout=1)
        assert claimed is not None
        assert claimed.lease_expires_at == base + timedelta(seconds=3)
    finally:
        release_writer.set()
        await asyncio.gather(blocker, return_exceptions=True)
        await peer.close()
        await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("exact_event_claim", (False, True), ids=("ordinary", "exact"))
async def test_implicit_claim_clock_waits_for_selected_delivery_serialization(
    tmp_path, exact_event_claim
):
    """A row lock longer than the lease cannot publish an expired implicit claim."""

    backend = SQLiteBackend(str(tmp_path / f"row-claim-{exact_event_claim}.db"))
    await backend.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:row-contention"
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clock = {"now": base}
    store.now_utc = lambda: clock["now"]  # type: ignore[method-assign]
    consumer = DurableConsumerRegistration(
        consumer_id="row-contention-worker",
        source="provider.message",
        agent_id=agent_id,
        lease_seconds=1,
    )
    await store.register_consumer(consumer)
    persisted = await store.persist_signal(
        _signal(agent_id=agent_id),
        agent_id=agent_id,
        source_event_id="provider:row-contention",
        retention_days=7,
    )
    selected = asyncio.Event()
    release_selected = asyncio.Event()
    original_lock = store._lock_claimable_delivery

    async def hold_selected_delivery(**kwargs):
        delivery_id = await original_lock(**kwargs)
        assert delivery_id is not None
        selected.set()
        await release_selected.wait()
        return delivery_id

    store._lock_claimable_delivery = hold_selected_delivery  # type: ignore[method-assign]
    try:
        if exact_event_claim:
            claim_task = asyncio.create_task(
                store.claim_delivery_for_event(
                    agent_id=agent_id,
                    consumer_id=consumer.consumer_id,
                    event_id=persisted.event_id,
                    executor_id="worker",
                )
            )
        else:
            claim_task = asyncio.create_task(
                store.claim_delivery(
                    agent_id=agent_id,
                    consumer_id=consumer.consumer_id,
                    executor_id="worker",
                )
            )
        await asyncio.wait_for(selected.wait(), timeout=1)
        # This models a PostgreSQL SELECT .. FOR UPDATE blocked beyond the
        # entire nominal lease. The later clock must determine the lease.
        clock["now"] = base + timedelta(seconds=2)
        release_selected.set()
        claimed = await asyncio.wait_for(claim_task, timeout=1)
        assert claimed is not None
        assert claimed.lease_expires_at == base + timedelta(seconds=3)

        # Explicit caller time remains an exact deterministic contract even
        # when row serialization waits.
        explicit = base + timedelta(seconds=10)
        assert await store.nack_delivery(
            agent_id=agent_id,
            consumer_id=consumer.consumer_id,
            delivery_id=claimed.delivery_id,
            lease_token=claimed.lease_token or "",
            error="make explicit retry due",
            now=clock["now"],
        ) is not None
        explicit_claim = (
            await store.claim_delivery_for_event(
                agent_id=agent_id,
                consumer_id=consumer.consumer_id,
                event_id=persisted.event_id,
                executor_id="worker-explicit",
                now=explicit,
            )
            if exact_event_claim
            else await store.claim_delivery(
                agent_id=agent_id,
                consumer_id=consumer.consumer_id,
                executor_id="worker-explicit",
                now=explicit,
            )
        )
        assert explicit_claim is not None
        assert explicit_claim.lease_expires_at == explicit + timedelta(seconds=1)
    finally:
        release_selected.set()
        await backend.close()


@pytest.mark.asyncio
async def test_registration_backfill_clock_is_sampled_after_contended_scope_handoff(tmp_path):
    """Registration does not backfill an event that expires while it waits for a writer."""

    path = tmp_path / "contended-registration-backfill.db"
    backend = SQLiteBackend(str(path))
    peer = SQLiteBackend(str(path))
    await backend.connect()
    await peer.connect()
    store = DurableSignalStore(backend)
    await store.initialize()
    agent_id = "did:agent:contended-registration"
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clock = {"now": base}
    store.now_utc = lambda: clock["now"]  # type: ignore[method-assign]
    persisted = await store.persist_signal(
        _signal(agent_id=agent_id),
        agent_id=agent_id,
        source_event_id="provider:contended-registration",
        retention_days=7,
    )
    await backend.execute(
        "UPDATE durable_signal_events SET retention_until = ? WHERE event_id = ?",
        (base + timedelta(seconds=1), persisted.event_id),
    )
    consumer = DurableConsumerRegistration(
        consumer_id="late-registration",
        source="provider.message",
        agent_id=agent_id,
    )
    entered_handoff = _observe_writer_slot_request(backend)
    writer_acquired = asyncio.Event()
    release_writer = asyncio.Event()

    async def hold_peer_writer():
        async with peer.transaction():
            await peer.execute("DELETE FROM durable_signal_consumers WHERE 0")
            writer_acquired.set()
            await release_writer.wait()

    blocker = asyncio.create_task(hold_peer_writer())
    try:
        await asyncio.wait_for(writer_acquired.wait(), timeout=1)
        registration_task = asyncio.create_task(store.register_consumer(consumer))
        await asyncio.wait_for(entered_handoff.wait(), timeout=1)
        clock["now"] = base + timedelta(seconds=2)
        release_writer.set()
        await asyncio.wait_for(registration_task, timeout=1)
        assert await store.list_deliveries(agent_id=agent_id) == []
    finally:
        release_writer.set()
        await asyncio.gather(blocker, return_exceptions=True)
        await peer.close()
        await backend.close()


@pytest.mark.asyncio
async def test_dispatcher_retention_sweep_preserves_other_agents_history(tmp_path):
    """A shared backend must never let agent A purge agent B's ledger."""
    path = tmp_path / "tenant-retention.db"
    backend_a, agent_a, dispatcher_a = await _dispatcher(path, "did:agent:a")
    backend_b, agent_b, dispatcher_b = await _dispatcher(path, "did:agent:b")
    try:
        for agent, dispatcher in (
            (agent_a, dispatcher_a),
            (agent_b, dispatcher_b),
        ):
            await dispatcher.register_durable_consumer(
                DurableConsumerRegistration(
                    consumer_id="workflow-wait",
                    source="provider.message",
                    agent_id=agent.did,
                )
            )
            result = await dispatcher.dispatch_signal(
                _signal(agent_id=agent.did),
                source_event_id=f"expired-{agent.did}",
            )
            assert result.status is Status.OK
            delivery = await dispatcher.claim_durable_delivery(
                consumer_id="workflow-wait", executor_id="worker"
            )
            assert delivery is not None
            assert await dispatcher.ack_durable_delivery(
                consumer_id="workflow-wait",
                delivery_id=delivery.delivery_id,
                lease_token=delivery.lease_token,
            )

        past = datetime.now(timezone.utc) - timedelta(seconds=1)
        await backend_a.execute(
            "UPDATE durable_signal_events SET retention_until = ?",
            (past,),
        )

        assert await dispatcher_a.purge_expired_durable_deliveries() == 1
        remaining = await backend_b.fetch_all(
            "SELECT agent_id FROM durable_signal_events ORDER BY agent_id"
        )
        assert remaining == [(agent_b.did,)]
    finally:
        await _close(backend_a, agent_a)
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_dispatcher_retention_preserves_source_counter_monotonicity(tmp_path):
    """The production dispatch/purge APIs retain a scope's durable counter."""

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "source-counter-retention.db", "did:agent:retention-counter"
    )
    try:
        before = await dispatcher.capture_durable_source_boundary(
            source="provider.message"
        )
        assert before.sequence == 0
        first = await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did), source_event_id="retention-counter:first"
        )
        assert first.status is Status.OK
        assert (
            await dispatcher.capture_durable_source_boundary(
                source="provider.message"
            )
        ).sequence == 1

        await backend.execute(
            "UPDATE durable_signal_events SET retention_until = ? "
            "WHERE agent_id = ? AND source = ?",
            (
                datetime.now(timezone.utc) - timedelta(seconds=1),
                agent.did,
                "provider.message",
            ),
        )
        assert await dispatcher.purge_expired_durable_deliveries() == 1
        assert await backend.fetch_val(
            "SELECT COUNT(*) FROM durable_signal_events "
            "WHERE agent_id = ? AND source = ?",
            (agent.did, "provider.message"),
        ) == 0
        # Only the production boundary API observes this counter; no retained
        # event remains from which it could re-derive the value.
        assert (
            await dispatcher.capture_durable_source_boundary(
                source="provider.message"
            )
        ).sequence == 1

        second = await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did, message="second"),
            source_event_id="retention-counter:second",
        )
        assert second.status is Status.OK
        assert (
            await dispatcher.capture_durable_source_boundary(
                source="provider.message"
            )
        ).sequence == 2
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("privacy_preset", "storage_marker"),
    (
        ("ephemeral", "none"),
        ("isolated", "temp"),
        ("deidentified", "deidentified"),
    ),
)
async def test_volatile_privacy_materializes_payload_correlated_wait_without_persisting_payload(
    tmp_path, privacy_preset, storage_marker
):
    """A volatile payload selector matches once, then replays only its safe row."""
    from kestrel_sovereign.privacy import get_privacy_preset

    path = tmp_path / f"volatile-wait-{privacy_preset}.db"
    agent_id = "did:agent:volatile"
    workflow_id = f"workflow-{privacy_preset}-42"
    secret = f"customer-{privacy_preset}@example.com"
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait",
        source="provider.message",
        agent_id=agent_id,
        correlation_selector=f"payload.workflow={workflow_id}",
    )

    backend, agent, dispatcher = await _dispatcher(path, agent_id)
    agent.privacy_config = get_privacy_preset(privacy_preset)
    try:
        await dispatcher.register_durable_consumer(consumer)
        live_signal = _signal(
            agent_id=agent_id,
            message=f" {secret} ",
            workflow=workflow_id,
        )
        result = await dispatcher.dispatch_signal(
            live_signal,
            source_event_id=f"volatile-{privacy_preset}",
        )

        assert result.status is Status.OK
        # The durable selector, normal source handler, and an immediate durable
        # claim receive the normalized signal, not the privacy projection used
        # for the durable event row.
        assert agent.action_payloads == [
            {"message": secret, "workflow": workflow_id}
        ]
        live_delivery = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="live-workflow-runner",
        )
        assert live_delivery is not None
        assert live_delivery.event.payload == {
            "message": secret,
            "workflow": workflow_id,
        }
        # A non-terminal retry leaves the same process's live handoff intact;
        # after shutdown, only the durable marker can be replayed.
        retry = await dispatcher.nack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id=live_delivery.delivery_id,
            lease_token=live_delivery.lease_token,
            error="simulate process restart before retry",
        )
        assert retry is not None and retry.status == RETRY
        assert live_delivery.delivery_id in dispatcher._transient_durable_handoffs
        assert [delivery.event_id for delivery in await dispatcher.list_durable_deliveries()] == [
            result.signal_id
        ]
        row = await backend.fetch_one(
            "SELECT payload FROM durable_signal_events WHERE agent_id = ?",
            (agent_id,),
        )
        assert row is not None
        assert json.loads(row[0]) == {"_privacy_gated": storage_marker}
        assert secret not in row[0]
        assert workflow_id not in row[0]
        await dispatcher.shutdown_durable_delivery()
        assert dispatcher._transient_durable_handoffs == {}
    finally:
        await _close(backend, agent)

    # Restart registration backfills from the projected row (which cannot
    # satisfy the payload selector), but the already-materialized delivery is
    # durable and therefore remains replayable exactly once.
    backend2, agent2, dispatcher2 = await _dispatcher(path, agent_id)
    agent2.privacy_config = get_privacy_preset(privacy_preset)
    try:
        await dispatcher2.register_durable_consumer(consumer)
        replayed = await dispatcher2.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="workflow-runner",
        )
        assert replayed is not None
        assert replayed.event.payload == {"_privacy_gated": storage_marker}
        assert await dispatcher2.ack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id=replayed.delivery_id,
            lease_token=replayed.lease_token,
        )
    finally:
        await _close(backend2, agent2)


@pytest.mark.asyncio
async def test_live_handoff_is_discarded_on_terminal_outcomes_and_lease_expiry(tmp_path):
    """Volatile payloads cannot outlive terminal or leased delivery state."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _dispatcher(tmp_path / "handoff-clear.db", "did:agent:one")
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait",
        source="provider.message",
        agent_id=agent.did,
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        assert (await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did, message="terminal-secret"),
            source_event_id="terminal-handoff",
        )).status is Status.OK
        acknowledged = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="live-workflow-runner",
        )
        assert acknowledged is not None
        assert acknowledged.delivery_id in dispatcher._transient_durable_handoffs
        assert await dispatcher.ack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id=acknowledged.delivery_id,
            lease_token=acknowledged.lease_token,
        )
        assert acknowledged.delivery_id not in dispatcher._transient_durable_handoffs

        assert (await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did, message="terminal-failure-secret"),
            source_event_id="terminal-failure-handoff",
        )).status is Status.OK
        terminal_failure = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="live-workflow-runner",
        )
        assert terminal_failure is not None
        assert terminal_failure.delivery_id in dispatcher._transient_durable_handoffs
        failed = await dispatcher.nack_durable_delivery(
            consumer_id=consumer.consumer_id,
            delivery_id=terminal_failure.delivery_id,
            lease_token=terminal_failure.lease_token,
            error="terminal worker failure",
            terminal=True,
        )
        assert failed is not None and failed.status == FAILED
        assert terminal_failure.delivery_id not in dispatcher._transient_durable_handoffs

        assert (await dispatcher.dispatch_signal(
            _signal(agent_id=agent.did, message="expired-secret"),
            source_event_id="expired-handoff",
        )).status is Status.OK
        expiring = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="live-workflow-runner",
        )
        assert expiring is not None
        handoff = dispatcher._transient_durable_handoffs[expiring.delivery_id]
        handoff.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        dispatcher._expire_transient_durable_handoff(
            expiring.delivery_id, handoff.expires_at
        )
        assert expiring.delivery_id not in dispatcher._transient_durable_handoffs
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_privacy_transition_waits_for_projection_and_durable_commit(tmp_path):
    """A NORMAL projection cannot commit after an EPHEMERAL transition wins."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _dispatcher(tmp_path / "privacy-race.db", "did:agent:one")
    agent.privacy_config = get_privacy_preset("normal")
    secret = "normal-before-transition@example.com"
    persist_entered = asyncio.Event()
    allow_persist = asyncio.Event()
    persist_committed = asyncio.Event()
    original_execute = backend.execute

    async def stall_event_insert(query, params=()):
        if "INSERT OR IGNORE INTO durable_signal_events" in query:
            persist_entered.set()
            await allow_persist.wait()
            result = await original_execute(query, params)
            persist_committed.set()
            return result
        return await original_execute(query, params)

    backend.execute = stall_event_insert

    async def transition_to_ephemeral():
        # ``privacy_transition()`` takes the gate exclusive; this double has
        # no turn machinery, so it takes only that last acquisition.
        async with agent._get_durable_persistence_gate().exclusive():
            # This point is reachable only after the dispatch's projection and
            # durable INSERT completed under the shared gate.
            assert persist_committed.is_set()
            agent.privacy_config = get_privacy_preset("ephemeral")

    try:
        dispatch_task = asyncio.create_task(
            dispatcher.dispatch_signal(
                _signal(agent_id=agent.did, message=secret),
                source_event_id="normal-to-ephemeral-race",
            )
        )
        await asyncio.wait_for(persist_entered.wait(), timeout=2)
        transition_task = asyncio.create_task(transition_to_ephemeral())
        await asyncio.sleep(0)
        assert not transition_task.done()

        allow_persist.set()
        result = await dispatch_task
        await transition_task
        assert result.status is Status.OK
        assert agent.privacy_config.is_ephemeral()

        row = await backend.fetch_one(
            "SELECT payload FROM durable_signal_events WHERE agent_id = ?",
            (agent.did,),
        )
        assert row is not None
        # The event was committed while the old NORMAL policy still held the
        # persistence gate; the mode change was not allowed to overtake it.
        assert secret in row[0]
    finally:
        backend.execute = original_execute
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_volatile_payload_selector_is_scoped_to_its_shared_database_tenant(tmp_path):
    """Transient matching cannot materialize another tenant's durable wait."""
    from kestrel_sovereign.privacy import get_privacy_preset

    path = tmp_path / "volatile-tenant-scope.db"
    backend_a, agent_a, dispatcher_a = await _dispatcher(path, "did:agent:a")
    backend_b, agent_b, dispatcher_b = await _dispatcher(path, "did:agent:b")
    agent_a.privacy_config = get_privacy_preset("ephemeral")
    agent_b.privacy_config = get_privacy_preset("ephemeral")
    workflow_id = "shared-workflow-42"
    secret = "tenant-a-customer@example.com"
    try:
        for agent, dispatcher in (
            (agent_a, dispatcher_a),
            (agent_b, dispatcher_b),
        ):
            await dispatcher.register_durable_consumer(
                DurableConsumerRegistration(
                    consumer_id="workflow-wait",
                    source="provider.message",
                    agent_id=agent.did,
                    correlation_selector=f"payload.workflow={workflow_id}",
                )
            )

        # A foreign envelope target does not change the owner of the durable
        # scope. The payload match belongs only to dispatcher A's tenant.
        result = await dispatcher_a.dispatch_signal(
            _signal(
                agent_id=agent_b.did,
                message=secret,
                workflow=workflow_id,
            ),
            source_event_id="tenant-a-volatile-event",
        )
        assert result.status is Status.OK
        assert [delivery.event_id for delivery in await dispatcher_a.list_durable_deliveries()] == [
            result.signal_id
        ]
        assert await dispatcher_b.claim_durable_delivery(
            consumer_id="workflow-wait", executor_id="tenant-b-runner"
        ) is None

        rows = await backend_a.fetch_all(
            "SELECT agent_id, payload FROM durable_signal_events ORDER BY agent_id"
        )
        assert rows == [(agent_a.did, '{"_privacy_gated": "none"}')]
        assert secret not in rows[0][1]
        assert workflow_id not in rows[0][1]
    finally:
        await _close(backend_a, agent_a)
        await _close(backend_b, agent_b)


@pytest.mark.asyncio
async def test_anonymous_selector_uses_the_persisted_redacted_payload_before_and_after_restart(
    tmp_path,
):
    """ANONYMOUS selector matching is identical for initial and replayed delivery."""
    from kestrel_sovereign.privacy import get_privacy_preset

    path = tmp_path / "anonymous-selector.db"
    agent_id = "did:agent:anonymous"
    secret = "customer@example.com"
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait",
        source="provider.message",
        agent_id=agent_id,
        correlation_selector="payload.message=[EMAIL_REDACTED]",
    )

    backend, agent, dispatcher = await _dispatcher(path, agent_id)
    agent.privacy_config = get_privacy_preset("anonymous")
    try:
        await dispatcher.register_durable_consumer(consumer)
        result = await dispatcher.dispatch_signal(
            _signal(agent_id=agent_id, message=secret),
            source_event_id="anonymous-selector-event",
        )

        assert result.status is Status.OK
        # The selector is evaluated against the anonymized event during the
        # persistence transaction, so its delivery exists before any claim.
        deliveries = await dispatcher.list_durable_deliveries()
        assert len(deliveries) == 1
        assert deliveries[0].event_id == result.signal_id
        assert deliveries[0].event.payload == {
            "message": "[EMAIL_REDACTED]",
            "workflow": "wf-1",
        }
        row = await backend.fetch_one(
            "SELECT payload FROM durable_signal_events WHERE agent_id = ?",
            (agent_id,),
        )
        assert row is not None
        assert secret not in row[0]
        assert json.loads(row[0]) == deliveries[0].event.payload
    finally:
        await _close(backend, agent)

    # Registering after a restart sees the same redacted payload.  It must not
    # backfill a second delivery or change the event a worker claims.
    backend2, agent2, dispatcher2 = await _dispatcher(path, agent_id)
    agent2.privacy_config = get_privacy_preset("anonymous")
    try:
        await dispatcher2.register_durable_consumer(consumer)
        assert len(await dispatcher2.list_durable_deliveries()) == 1
        replayed = await dispatcher2.claim_durable_delivery(
            consumer_id=consumer.consumer_id,
            executor_id="workflow-runner",
        )
        assert replayed is not None
        assert replayed.event.payload == {
            "message": "[EMAIL_REDACTED]",
            "workflow": "wf-1",
        }
    finally:
        await _close(backend2, agent2)


@pytest.mark.asyncio
@pytest.mark.parametrize("correlated", (True, False))
async def test_anonymous_projection_keeps_only_named_correlation_keys_verbatim(
    tmp_path, correlated
):
    """A key a ``SignalWithDurableCorrelation`` names survives ANONYMOUS
    storage so its selector still matches (#3295); every other value, and the
    same key on an ordinary signal, is anonymized."""
    from kestrel_sovereign.privacy import get_privacy_preset

    agent_id = "did:agent:correlated"
    workflow = "wf-12345"
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "correlated.db", agent_id
    )
    agent.privacy_config = get_privacy_preset("anonymous")
    try:
        await dispatcher.register_durable_consumer(
            DurableConsumerRegistration(
                consumer_id="workflow-wait",
                source="provider.message",
                agent_id=agent_id,
                correlation_selector=f"payload.workflow={workflow}",
            )
        )
        base = _signal(
            agent_id=agent_id, message="customer@example.com", workflow=workflow
        )
        signal = (
            SignalWithDurableCorrelation(
                source=base.source,
                kind=base.kind,
                mode=base.mode,
                payload=base.payload,
                target_agent=base.target_agent,
                durable_correlation_keys=frozenset({"workflow"}),
            )
            if correlated
            else base
        )
        result = await dispatcher.dispatch_signal(signal)
        assert result.status is Status.OK

        row = await backend.fetch_one(
            "SELECT payload FROM durable_signal_events WHERE agent_id = ?",
            (agent_id,),
        )
        assert row is not None
        assert json.loads(row[0]) == {
            "message": "[EMAIL_REDACTED]",
            "workflow": workflow if correlated else "wf-[ZIP_REDACTED]",
        }
        deliveries = await dispatcher.list_durable_deliveries()
        assert len(deliveries) == (1 if correlated else 0)
    finally:
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("privacy_preset", "expected_storage", "expects_anonymization"),
    (
        ("ephemeral", "none", False),
        ("isolated", "temp", False),
        ("deidentified", "deidentified", False),
        ("anonymous", None, True),
        ("normal", None, False),
        ("public", None, False),
    ),
)
async def test_channel_signal_durable_payload_honors_agent_privacy_contract(
    tmp_path, privacy_preset, expected_storage, expects_anonymization
):
    """The real dispatcher must not bypass channel privacy at its DB boundary."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend = SQLiteBackend(str(tmp_path / f"privacy-{privacy_preset}.db"))
    await backend.connect()
    agent = _Agent("did:agent:privacy")
    agent.privacy_config = get_privacy_preset(privacy_preset)
    store = SignalLogStore(backend)
    await store.initialize()
    registry = SourceRegistry()
    registry.register(build_channel_message_registration())
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=store,
    )
    try:
        result = await dispatcher.dispatch_signal(
            Signal(
                source="channel.message",
                kind="inbound",
                mode=SignalMode.COGNITION,
                payload={
                    "message_id": "channel-event-1",
                    "channel_type": "telegram",
                    "sender": "alice@example.com",
                    "recipient": "bot",
                    "content": "Contact alice@example.com for the secret",
                    "metadata": {"reply_to": "alice@example.com"},
                },
                target_agent=agent.did,
            ),
            source_event_id="channel-event-1",
        )
        assert result.status is Status.OK
        row = await backend.fetch_one(
            "SELECT payload FROM durable_signal_events WHERE agent_id = ?",
            (agent.did,),
        )
        assert row is not None
        persisted_payload = json.loads(row[0])
        if expected_storage is not None:
            assert persisted_payload == {"_privacy_gated": expected_storage}
            assert "alice@example.com" not in row[0]
        elif expects_anonymization:
            assert "alice@example.com" not in row[0]
            assert "[EMAIL_REDACTED]" in row[0]
        else:
            assert persisted_payload["content"] == "Contact alice@example.com for the secret"
            assert persisted_payload["sender"] == "alice@example.com"
    finally:
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_postgres_registration_handoff_uses_a_transaction_scoped_scope_lock():
    """Pin the PostgreSQL primitive; concurrency belongs to integration tests."""

    class _PostgresBackend:
        backend_type = "postgres"
        fetch_val = AsyncMock(return_value=None)

    store = DurableSignalStore(_PostgresBackend())
    await store._lock_scope_handoff(
        agent_id="did:agent:one", source="provider.message"
    )

    _PostgresBackend.fetch_val.assert_awaited_once_with(
        "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))",
        ("durable-signal:did:agent:one:provider.message",),
    )


@pytest.mark.asyncio
async def test_postgres_boundary_locks_handoff_before_sampling_source_row():
    """Pin the post-wait FOR UPDATE sample used by multi-replica capture."""

    calls: list[str] = []

    class _PostgresBackend:
        backend_type = "postgres"

        @asynccontextmanager
        async def transaction(self):
            calls.append("transaction")
            yield

        async def fetch_val(self, query, params=()):
            if "pg_advisory_xact_lock" in query:
                calls.append("handoff")
                return None
            if "backfill_completed" in query:
                assert calls[-1] == "handoff"
                calls.append("completion")
                return True
            if "durable_signal_source_sequence_seen" in query:
                assert calls[-1] == "sample-high-water"
                calls.append("sample-seen")
                return None
            assert "ORDER BY source_sequence DESC LIMIT 1" in query
            assert calls[-1] == "sample-seen"
            calls.append("retained-max")
            return 7

        async def execute(self, query, params=()):
            if "durable_signal_source_sequences" in query:
                assert calls[-1] == "completion"
                calls.append("ensure-primary")
            elif "durable_signal_source_sequence_high_water" in query:
                assert calls[-1] == "sample-recovery"
                calls.append("ensure-high-water")
            elif "durable_signal_source_sequence_seen" in query:
                assert calls[-1] == "retained-max"
                calls.append("repair-seen")
            else:
                assert "durable_signal_source_sequence_recovery" in query
                assert calls[-1] == "sample-primary"
                calls.append("ensure-recovery")
            return 0

        async def fetch_one(self, query, params=()):
            assert query.rstrip().endswith("FOR UPDATE")
            if "durable_signal_source_sequences" in query:
                assert calls[-1] == "ensure-primary"
                calls.append("sample-primary")
            elif "durable_signal_source_sequence_high_water" in query:
                assert calls[-1] == "ensure-high-water"
                calls.append("sample-high-water")
            else:
                assert "durable_signal_source_sequence_recovery" in query
                assert calls[-1] == "ensure-recovery"
                calls.append("sample-recovery")
            return (7,)

    boundary = await DurableSignalStore(_PostgresBackend()).capture_source_boundary(
        agent_id="did:agent:one", source="provider.message"
    )

    assert calls == [
        "transaction",
        "handoff",
        "completion",
        "ensure-primary",
        "sample-primary",
        "ensure-recovery",
        "sample-recovery",
        "ensure-high-water",
        "sample-high-water",
        "sample-seen",
        "retained-max",
        "repair-seen",
    ]
    assert boundary.sequence == 7


@pytest.mark.asyncio
async def test_postgres_recovery_adoption_locks_all_primaries_before_recovery():
    """Migration preserves deterministic exact-ledger relation/row ordering."""

    calls: list[str] = []

    class _PostgresBackend:
        backend_type = "postgres"

        async def fetch_all(self, query, params=()):
            normalized = " ".join(query.split())
            if "FROM durable_signal_source_sequences" in normalized:
                assert normalized.endswith("ORDER BY agent_id, source FOR UPDATE")
                calls.append("lock-all-primary")
                return [("agent-a", "source-a", 2), ("agent-b", "source-b", 0)]
            if "FROM durable_signal_source_sequence_recovery" in normalized:
                assert calls[-1] == "merge-high-water:agent-b:source-b"
                assert normalized.endswith("ORDER BY agent_id, source FOR UPDATE")
                calls.append("lock-all-recovery")
                return [("agent-a", "source-a", 2), ("agent-b", "source-b", 0)]
            assert "FROM durable_signal_source_sequence_high_water" in normalized
            assert calls[-1] == "merge-high-water:agent-b:source-b"
            assert normalized.endswith("ORDER BY agent_id, source FOR UPDATE")
            calls.append("lock-all-high-water")
            return [("agent-a", "source-a", 2), ("agent-b", "source-b", 0)]

        async def execute(self, query, params=()):
            if "durable_signal_source_sequence_recovery" in query:
                assert calls and calls[0] == "lock-all-primary"
                calls.append(f"adopt-recovery:{params[0]}:{params[1]}")
            elif "durable_signal_source_sequence_high_water" in query:
                calls.append(f"merge-high-water:{params[0]}:{params[1]}")
            else:
                assert "durable_signal_source_sequence_seen" in query
                assert calls[-1] == "lock-all-high-water"
                calls.append(f"mark-seen:{params[0]}:{params[1]}")
            return 1

    await DurableSignalStore(_PostgresBackend())._adopt_source_sequence_recovery()
    assert calls == [
        "lock-all-primary",
        "adopt-recovery:agent-a:source-a",
        "merge-high-water:agent-a:source-a",
        "adopt-recovery:agent-b:source-b",
        "merge-high-water:agent-b:source-b",
        "lock-all-recovery",
        "merge-high-water:agent-a:source-a",
        "merge-high-water:agent-b:source-b",
        "lock-all-high-water",
        "mark-seen:agent-a:source-a",
    ]


@pytest.mark.asyncio
async def test_postgres_schema_bootstrap_uses_its_standard_advisory_lock_transaction():
    """PostgreSQL bootstrap retains its ordinary transaction capability."""

    transaction_entries: list[None] = []

    class _PostgresBackend:
        backend_type = "postgres"
        fetch_val = AsyncMock(return_value=None)

        @asynccontextmanager
        async def transaction(self):
            transaction_entries.append(None)
            yield

    store = DurableSignalStore(_PostgresBackend())
    async with store._schema_bootstrap_transaction():
        pass

    assert transaction_entries == [None]
    _PostgresBackend.fetch_val.assert_awaited_once_with(
        "SELECT pg_advisory_xact_lock(hashtext('kestrel.durable_signal.bootstrap'))"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("catalog_row", "expected"),
    (
        (None, (False, False, False, False, False, False)),
        (
            (False, True, False, "source_sequence IS NOT NULL"),
            (True, False, True, False, False, False),
        ),
        (
            (
                False,
                True,
                True,
                "source_sequence IS NOT NULL AND source_sequence >= 1",
            ),
            (True, False, True, True, True, False),
        ),
        (
            (
                True,
                True,
                True,
                "((source_sequence IS NOT NULL) AND (source_sequence >= (1)::bigint))",
            ),
            (True, True, True, True, True, True),
        ),
    ),
)
async def test_postgres_source_sequence_state_uses_catalog_markers(
    catalog_row, expected
):
    """Completion requires NOT NULL plus the validated desired CHECK shape."""

    class _PostgresBackend:
        backend_type = "postgres"
        fetch_one = AsyncMock(return_value=catalog_row)

    state = await DurableSignalStore(
        _PostgresBackend()
    )._source_sequence_schema_state()

    assert (
        state.column_exists,
        state.enforced,
        state.fence_exists,
        state.fence_validated,
        state.fence_definition_valid,
        state.column_not_null,
    ) == expected
    query, params = _PostgresBackend.fetch_one.await_args.args
    assert "pg_attribute" in query and "pg_constraint" in query
    assert params == (
        "durable_signal_events_source_sequence_not_null",
        "durable_signal_events",
    )


@pytest.mark.asyncio
async def test_postgres_replaces_a_stale_named_source_sequence_fence():
    """The owned name cannot preserve an older non-NULL-only definition."""

    statements: list[str] = []

    class _PostgresBackend:
        backend_type = "postgres"

        async def execute(self, query, params=()):
            statements.append(" ".join(query.split()))
            return 0

    store = DurableSignalStore(_PostgresBackend())
    await store._install_postgres_source_sequence_fence(
        SimpleNamespace(
            column_exists=True,
            fence_exists=True,
            fence_definition_valid=False,
        )
    )

    assert len(statements) == 2
    assert statements[0].endswith(
        "DROP CONSTRAINT durable_signal_events_source_sequence_not_null"
    )
    assert (
        "CHECK (source_sequence IS NOT NULL AND source_sequence >= 1) NOT VALID"
        in statements[1]
    )


@pytest.mark.asyncio
async def test_postgres_recovery_sync_validates_shape_and_repairs_atomically():
    """The rolling-upgrade mirror converges its four objects as one family."""

    definitions = DurableSignalStore.SOURCE_SEQUENCE_RECOVERY_DEFINITIONS

    def valid_trigger_rows():
        return [
            (
                definition.trigger_name,
                definition.trigger_type,
                "O",
                "",
                True,
                True,
                False,
                False,
                definition.transition_table,
                None,
                definition.function_name,
                True,
                definition.function_body,
                "plpgsql",
                0,
                True,
                "f",
                False,
                False,
                False,
                "v",
                "u",
                True,
            )
            for definition in definitions
        ]

    def valid_function_rows():
        return [
            (
                definition.function_name,
                "",
                definition.function_body,
                "plpgsql",
                0,
                True,
                "f",
                False,
                False,
                False,
                "v",
                "u",
                True,
            )
            for definition in definitions
        ]

    class _CatalogBackend:
        backend_type = "postgres"

        def __init__(self):
            self.statements: list[str] = []
            self.repaired = False

        async def fetch_all(self, query, params=()):
            if "FROM pg_trigger" in query:
                if self.repaired:
                    return valid_trigger_rows()
                return [
                    (
                        "durable_signal_events_source_sequence_recovery_sync",
                        21,
                        "D",
                        "18",
                        False,
                        False,
                        True,
                        True,
                        None,
                        None,
                        "kestrel_durable_signal_source_sequence_recovery_sync",
                        True,
                        "BEGIN RETURN NEW; END",
                        "plpgsql",
                        0,
                        True,
                        "f",
                        False,
                        False,
                        False,
                        "v",
                        "u",
                        True,
                    )
                ]
            if self.repaired:
                return valid_function_rows()
            return [
                (
                    "kestrel_durable_signal_source_sequence_recovery_sync",
                    "",
                    "BEGIN RETURN NEW; END",
                    "plpgsql",
                    0,
                    True,
                    "f",
                    False,
                    False,
                    False,
                    "v",
                    "u",
                    True,
                )
            ]

        async def execute(self, query, params=()):
            self.statements.append(" ".join(query.split()))
            if len(self.statements) == 6:
                self.repaired = True
            return 0

    backend = _CatalogBackend()
    store = DurableSignalStore(backend)
    await store._ensure_postgres_source_sequence_recovery_sync()

    assert len(backend.statements) == 6
    assert backend.statements[0].startswith("DROP TRIGGER IF EXISTS")
    assert backend.statements[1].startswith("DROP FUNCTION IF EXISTS")
    assert "CREATE FUNCTION" in backend.statements[2]
    assert "CREATE FUNCTION" in backend.statements[3]
    assert "AFTER INSERT ON durable_signal_events REFERENCING NEW TABLE" in backend.statements[4]
    assert "AFTER UPDATE ON durable_signal_events REFERENCING NEW TABLE" in backend.statements[5]
    assert all("FOR EACH STATEMENT" in sql for sql in backend.statements[4:])


def test_postgres_recovery_family_is_definition_fingerprinted_and_statement_level():
    """INSERT/UPDATE use legal, distinct transition-table trigger syntax."""

    definitions = DurableSignalStore.SOURCE_SEQUENCE_RECOVERY_DEFINITIONS
    assert [definition.role for definition in definitions] == ["insert", "update"]
    fingerprints = {
        definition.trigger_name.rsplit("_", 1)[-1]
        for definition in definitions
    } | {
        definition.function_name.rsplit("_", 1)[-1]
        for definition in definitions
    }
    assert len(fingerprints) == 1
    assert all(len(definition.trigger_name) <= 63 for definition in definitions)
    assert all(len(definition.function_name) <= 63 for definition in definitions)
    assert "AFTER INSERT ON" in definitions[0].trigger_ddl
    assert "AFTER UPDATE ON" in definitions[1].trigger_ddl
    assert all("REFERENCING NEW TABLE AS" in item.trigger_ddl for item in definitions)
    assert all("FOR EACH STATEMENT" in item.trigger_ddl for item in definitions)
    assert all("UPDATE OF" not in item.trigger_ddl for item in definitions)
    assert all("INSERT OR UPDATE" not in item.trigger_ddl for item in definitions)
    assert all("MAX(source_sequence)" in item.function_body for item in definitions)
    assert all("GROUP BY agent_id, source" in item.function_body for item in definitions)


def test_postgres_counter_fence_is_definition_fingerprinted_and_row_atomic():
    """The primary legacy API clamps before exposure and mirrors after writes."""

    before, after = DurableSignalStore.SOURCE_SEQUENCE_COUNTER_FENCE_DEFINITIONS
    fingerprints = {
        item.trigger_name.rsplit("_", 1)[-1] for item in (before, after)
    } | {
        item.function_name.rsplit("_", 1)[-1] for item in (before, after)
    }
    assert len(fingerprints) == 1
    assert before.role == "before"
    assert "BEFORE INSERT OR UPDATE" in before.trigger_ddl
    assert "NEW.current_sequence := recovered" in before.function_body
    assert "both exact counter copies were lost" in before.function_body
    assert "recovered < 1" in before.function_body
    # #3218: the loss decision is taken from ONE statement. Under READ
    # COMMITTED each PL/pgSQL statement has its own snapshot, so reading the
    # copies in one statement and ``seen`` in another let a concurrent writer
    # commit in between and the fence raised for a scope that lost nothing.
    assert before.function_body.count("INTO ") == 1
    assert "INTO seen_scope, recovered" in before.function_body
    decision = before.function_body.split("INTO seen_scope, recovered")[0]
    assert decision.count("SELECT") == 4  # one outer SELECT, three subqueries
    assert "IF seen_scope AND recovered < 1 THEN" in before.function_body
    assert after.role == "after"
    assert "AFTER INSERT OR UPDATE" in after.trigger_ddl
    assert "GREATEST(" in after.function_body
    assert all("FOR EACH ROW" in item.trigger_ddl for item in (before, after))
    assert all(len(item.trigger_name) <= 63 for item in (before, after))
    assert all(len(item.function_name) <= 63 for item in (before, after))


def test_postgres_backfill_is_a_joined_update_not_a_correlated_lookup():
    """The PostgreSQL target joins one bounded ranked batch without subqueries."""

    backend = SimpleNamespace(backend_type="postgres")
    sql = " ".join(
        DurableSignalStore(
            backend
        )._postgres_source_sequence_backfill_update_sql().split()
    )
    assert "WITH batch_event_ids AS MATERIALIZED" in sql
    assert "FROM durable_signal_source_sequence_event_work" in sql
    assert "LIMIT ? FOR UPDATE" in sql
    assert "UPDATE durable_signal_events AS target" in sql
    assert "FROM ranked_source_events AS ranked" in sql
    assert "target.event_id = ranked.event_id" in sql
    assert "SET source_sequence = ? + ranked.sequence_offset" in sql
    assert "RETURNING target.source_sequence" in sql
    assert "DELETE FROM durable_signal_source_sequence_event_work" in sql
    assert "SELECT COUNT(*) FROM removed_work" in sql
    assert "SELECT ranked.sequence_offset" not in sql
    assert "WHERE event_id IN" not in sql


@pytest.mark.asyncio
async def test_postgres_source_sequence_index_catalog_reads_unique_semantics():
    """Catalog proof includes timing and PostgreSQL 16 NULL equality flags."""

    class _PostgresBackend:
        backend_type = "postgres"
        fetch_one = AsyncMock(return_value=None)

    store = DurableSignalStore(_PostgresBackend())
    assert await store._postgres_source_sequence_index_catalog() is None

    query, params = _PostgresBackend.fetch_one.await_args.args
    assert "index_row.indimmediate" in query
    assert "index_row.indnullsnotdistinct" in query
    assert "constraint_row.conindid = index_relation.oid" in query
    assert params == (
        store.SOURCE_SEQUENCE_SCOPE_INDEX,
        store.EVENTS,
    )


@pytest.mark.parametrize(
    ("catalog_index", "replacement"),
    (
        (15, (101, 100, 0)),
        (16, (101, 100, 0)),
        (17, (200, 203, 202)),
        (18, (200, 203, 202)),
        (19, False),
        (20, True),
    ),
    ids=(
        "index-collation",
        "column-collation",
        "index-opclass",
        "default-opclass",
        "deferred-uniqueness",
        "nulls-not-distinct",
    ),
)
def test_postgres_source_sequence_index_rejects_nondefault_semantics(
    catalog_index, replacement
):
    """Exact names/keys are insufficient when equality semantics differ."""

    valid = [
        999,
        "i",
        True,
        True,
        True,
        True,
        False,
        False,
        "btree",
        3,
        3,
        True,
        True,
        ("agent_id", "source", "source_sequence"),
        (0, 0, 0),
        (100, 100, 0),
        (100, 100, 0),
        (200, 201, 202),
        (200, 201, 202),
        True,
        False,
        None,
    ]
    assert DurableSignalStore._postgres_source_sequence_index_catalog_valid(valid)

    malformed = list(valid)
    malformed[catalog_index] = replacement
    assert not DurableSignalStore._postgres_source_sequence_index_catalog_valid(
        malformed
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trigger_index", "replacement"),
    (
        (2, "D"),  # disabled
        (4, False),  # qualified with WHEN
        (5, False),  # constraint trigger
        (6, True),  # deferrable
        (7, True),  # initially deferred
        (8, "wrong_transition"),
        (12, "BEGIN RETURN NULL; END"),
        (22, False),  # function-local configuration/search_path
    ),
)
async def test_postgres_recovery_catalog_rejects_untrusted_trigger_shapes(
    trigger_index, replacement
):
    """Every operational trigger/function attribute is completion evidence."""

    definitions = DurableSignalStore.SOURCE_SEQUENCE_RECOVERY_DEFINITIONS
    trigger_rows = []
    function_rows = []
    for definition in definitions:
        trigger_rows.append(
            (
                definition.trigger_name,
                definition.trigger_type,
                "O",
                "",
                True,
                True,
                False,
                False,
                definition.transition_table,
                None,
                definition.function_name,
                True,
                definition.function_body,
                "plpgsql",
                0,
                True,
                "f",
                False,
                False,
                False,
                "v",
                "u",
                True,
            )
        )
        function_rows.append(
            (
                definition.function_name,
                "",
                definition.function_body,
                "plpgsql",
                0,
                True,
                "f",
                False,
                False,
                False,
                "v",
                "u",
                True,
            )
        )
    malformed = list(trigger_rows[0])
    malformed[trigger_index] = replacement
    trigger_rows[0] = tuple(malformed)

    class _CatalogBackend:
        backend_type = "postgres"

        async def fetch_all(self, query, params=()):
            return trigger_rows if "FROM pg_trigger" in query else function_rows

    assert not await DurableSignalStore(
        _CatalogBackend()
    )._postgres_source_sequence_recovery_sync_valid()


@pytest.mark.asyncio
async def test_postgres_recovery_catalog_rejects_malformed_and_superseded_functions():
    """A valid desired pair plus any stale or malformed function is not trusted."""

    definitions = DurableSignalStore.SOURCE_SEQUENCE_RECOVERY_DEFINITIONS
    trigger_rows = [
        (
            item.trigger_name, item.trigger_type, "O", "", True, True,
            False, False, item.transition_table, None, item.function_name, True,
            item.function_body, "plpgsql", 0, True, "f", False, False, False,
            "v", "u", True,
        )
        for item in definitions
    ]
    function_rows = [
        (
            item.function_name, "", item.function_body, "plpgsql", 0, True,
            "f", False, False, False, "v", "u", True,
        )
        for item in definitions
    ]
    malformed = list(function_rows[0])
    malformed[2] = "BEGIN RETURN NULL; END"
    function_rows[0] = tuple(malformed)
    function_rows.append(
        (
            DurableSignalStore.SOURCE_SEQUENCE_RECOVERY_FUNCTION_PREFIX
            + "u_deadbeef",
            "",
            definitions[1].function_body,
            "plpgsql",
            0,
            True,
            "f",
            False,
            False,
            False,
            "v",
            "u",
            True,
        )
    )

    class _CatalogBackend:
        backend_type = "postgres"

        async def fetch_all(self, query, params=()):
            return trigger_rows if "FROM pg_trigger" in query else function_rows

    assert not await DurableSignalStore(
        _CatalogBackend()
    )._postgres_source_sequence_recovery_sync_valid()


@pytest.mark.asyncio
async def test_postgres_validation_and_not_null_enforcement_are_separate_phases():
    """The final ACCESS EXCLUSIVE phase performs only metadata enforcement."""

    statements: list[str] = []

    class _PostgresBackend:
        backend_type = "postgres"

        async def execute(self, query, params=()):
            statements.append(" ".join(query.split()))
            return 0

    store = DurableSignalStore(_PostgresBackend())
    await store._validate_postgres_source_sequence_fence(
        SimpleNamespace(fence_validated=False)
    )
    await store._enforce_postgres_source_sequence_required(
        SimpleNamespace(
            fence_exists=True,
            fence_definition_valid=True,
            fence_validated=True,
            column_not_null=False,
        )
    )

    assert len(statements) == 2
    assert "VALIDATE CONSTRAINT" in statements[0]
    assert statements[1].endswith("ALTER COLUMN source_sequence SET NOT NULL")


@pytest.mark.asyncio
async def test_postgres_not_null_enforcement_refuses_unvalidated_fence():
    """Catalog validation cannot be inferred inside the ACCESS EXCLUSIVE phase."""

    class _PostgresBackend:
        backend_type = "postgres"
        execute = AsyncMock(return_value=0)

    store = DurableSignalStore(_PostgresBackend())
    with pytest.raises(RuntimeError, match="requires a validated write fence"):
        await store._enforce_postgres_source_sequence_required(
            SimpleNamespace(
                fence_exists=True,
                fence_definition_valid=True,
                fence_validated=False,
                column_not_null=False,
            )
        )

    _PostgresBackend.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_sqlite_schema_bootstrap_requests_an_immediate_transaction():
    """Schema migration acquires SQLite's writer slot before inspecting tables."""

    immediate_requests: list[bool] = []

    class _SQLiteBackend:
        backend_type = "sqlite"

        @asynccontextmanager
        async def transaction(self, *, immediate: bool = False):
            immediate_requests.append(immediate)
            yield

    store = DurableSignalStore(_SQLiteBackend())
    async with store._schema_bootstrap_transaction():
        pass

    assert immediate_requests == [True]


@pytest.mark.asyncio
async def test_sqlite_schema_bootstrap_rejects_backends_without_immediate_transactions():
    """A SQLite backend cannot silently fall back to a deferred bootstrap."""

    class _IncompatibleSQLiteBackend:
        backend_type = "sqlite"

        @asynccontextmanager
        async def transaction(self):
            yield

    store = DurableSignalStore(_IncompatibleSQLiteBackend())

    with pytest.raises(
        RuntimeError,
        match=r"SQLite durable signal delivery requires transaction\(immediate=True\)",
    ):
        async with store._schema_bootstrap_transaction():
            pass


@pytest.mark.asyncio
async def test_postgres_durable_owner_and_recovery_binds_preserve_aware_utc_instants():
    """TIMESTAMPTZ owner/lease operations retain instants, unlike naive TIMESTAMP binds."""
    from kestrel_sovereign.storage.db.postgres import PostgresBackend

    captured: list[tuple[str, tuple]] = []

    class _PostgresBackend:
        backend_type = "postgres"
        fetch_val = AsyncMock(return_value=None)

        @asynccontextmanager
        async def transaction(self):
            yield

        async def execute(self, query, params=()):
            captured.append((query, PostgresBackend._strip_tz(params)))
            return 1

    store = DurableSignalStore(_PostgresBackend())
    central = datetime(2026, 8, 10, 7, tzinfo=timezone(timedelta(hours=-5)))
    expected = datetime(2026, 8, 10, 12, tzinfo=timezone.utc)

    await store.heartbeat_runtime_owner(
        agent_id="did:agent:one", owner_id="dispatcher:owner", now=central
    )
    await store.recover_abandoned_leases(
        agent_id="did:agent:one",
        recovering_owner_id="dispatcher:recovery",
        stale_before=central - timedelta(minutes=2),
        now=central,
    )

    bound_instants = [
        value
        for _query, params in captured
        for value in params
        if isinstance(value, datetime)
    ]
    assert bound_instants
    assert all(value.tzinfo == timezone.utc for value in bound_instants)
    assert expected in bound_instants
    assert all("::TIMESTAMPTZ" in query for query, _params in captured[1:])

    # The generic Postgres path still binds naive values for legacy TIMESTAMP
    # columns, as the UTC wall time of an aware one (#4533).
    naive = datetime(2026, 8, 10, 12)
    legacy_aware = datetime(2026, 8, 10, 7, tzinfo=timezone(timedelta(hours=-5)))
    assert PostgresBackend._strip_tz((naive, legacy_aware)) == (
        naive,
        datetime(2026, 8, 10, 12),
    )

    class _SQLiteBackend:
        backend_type = "sqlite"

    assert DurableSignalStore(_SQLiteBackend()).to_timestamp_param(central) == central.isoformat()


@pytest.mark.asyncio
async def test_sqlite_registration_handoff_reserves_the_writer_slot_before_reads():
    """Pin the SQLite primitive used by the cross-instance integration race."""

    class _SQLiteBackend:
        backend_type = "sqlite"
        execute = AsyncMock(return_value=0)

    store = DurableSignalStore(_SQLiteBackend())
    await store._lock_scope_handoff(
        agent_id="did:agent:one", source="provider.message"
    )

    _SQLiteBackend.execute.assert_awaited_once_with(
        "DELETE FROM durable_signal_consumers WHERE 0"
    )


def test_sync_shutdown_without_a_running_loop_fails_before_claiming_cleanup():
    """The compatibility seam must not claim a durable release it cannot run."""
    dispatcher = SignalDispatcher(
        agent=SimpleNamespace(did="did:agent:no-loop"),
        registry=SourceRegistry(),
        lock_manager=OrderedLockManager(),
        store=SimpleNamespace(backend=object()),
    )

    with pytest.raises(RuntimeError, match="requires a running event loop"):
        dispatcher.shutdown()

    assert dispatcher._durable_shutdown is False
    assert dispatcher._durable_shutdown_completion is None


@pytest.mark.asyncio
async def test_sync_shutdown_drains_an_admitted_persistence_before_releasing_owner(
    tmp_path,
):
    """The sync seam linearizes with a real SQLite event transaction."""
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "sync-shutdown-admitted-persistence.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    original_persist = dispatcher._durable_store.persist_signal
    persist_entered = asyncio.Event()
    allow_persist = asyncio.Event()
    dispatch_task = None
    async_shutdown_task = None
    completion = None
    backend_closed = False

    async def block_persist(*args, **kwargs):
        persist_entered.set()
        await allow_persist.wait()
        return await original_persist(*args, **kwargs)

    dispatcher._durable_store.persist_signal = block_persist
    try:
        await dispatcher.register_durable_consumer(consumer)
        dispatch_task = asyncio.create_task(
            dispatcher.dispatch_signal(
                _signal(agent_id=agent.did, message="sync-admitted-persistence"),
                source_event_id="sync-admitted-persistence",
            )
        )
        await asyncio.wait_for(persist_entered.wait(), timeout=1.0)

        dispatcher.shutdown()
        completion = dispatcher._durable_shutdown_completion
        assert completion is not None and not completion.done()
        dispatcher.shutdown()
        assert dispatcher._durable_shutdown_completion is completion
        async_shutdown_task = asyncio.create_task(dispatcher.shutdown_durable_delivery())
        await asyncio.sleep(0)
        assert dispatcher._durable_shutdown_completion is completion
        assert not async_shutdown_task.done()
        await _assert_late_durable_calls_fail_safely(
            dispatcher, agent=agent, consumer=consumer
        )

        allow_persist.set()
        assert (await dispatch_task).status is Status.OK
        await async_shutdown_task
        await _assert_sync_shutdown_drained(backend, agent, dispatcher, completion)
        backend_closed = True
    finally:
        allow_persist.set()
        dispatcher._durable_store.persist_signal = original_persist
        if dispatch_task is not None and not dispatch_task.done():
            await dispatch_task
        if async_shutdown_task is not None and not async_shutdown_task.done():
            await async_shutdown_task
        if not backend_closed:
            await _finish_sync_shutdown_test(backend, agent, dispatcher)


@pytest.mark.asyncio
async def test_sync_shutdown_drains_an_admitted_outcome_log_before_releasing_owner(
    tmp_path,
):
    """The sync seam cannot discard sidecars while an accepted log is live."""
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "sync-shutdown-admitted-log.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    original_append = dispatcher._store._append_original_outcome
    append_entered = asyncio.Event()
    allow_append = asyncio.Event()
    dispatch_task = None
    completion = None
    backend_closed = False

    async def block_append(*args, **kwargs):
        append_entered.set()
        await allow_append.wait()
        return await original_append(*args, **kwargs)

    dispatcher._store._append_original_outcome = block_append
    try:
        dispatch_task = asyncio.create_task(
            dispatcher.dispatch_signal(
                _signal(agent_id=agent.did, message="sync-admitted-log"),
                source_event_id="sync-admitted-log",
            )
        )
        await asyncio.wait_for(append_entered.wait(), timeout=1.0)

        dispatcher.shutdown()
        completion = dispatcher._durable_shutdown_completion
        assert completion is not None and not completion.done()
        assert dispatcher._outcome_log_tasks
        await _assert_late_durable_calls_fail_safely(
            dispatcher, agent=agent, consumer=consumer
        )

        allow_append.set()
        assert (await dispatch_task).status is Status.OK
        await _assert_sync_shutdown_drained(backend, agent, dispatcher, completion)
        backend_closed = True
    finally:
        allow_append.set()
        dispatcher._store._append_original_outcome = original_append
        if dispatch_task is not None and not dispatch_task.done():
            await dispatch_task
        if not backend_closed:
            await _finish_sync_shutdown_test(backend, agent, dispatcher)


@pytest.mark.asyncio
async def test_sync_shutdown_drains_an_admitted_initialization_before_releasing_owner(
    tmp_path,
):
    """An owner registration admitted before sync shutdown is always stopped."""
    backend = SQLiteBackend(str(tmp_path / "sync-shutdown-initialization.db"))
    await backend.connect()
    log_store = SignalLogStore(backend)
    await log_store.initialize()
    agent = _Agent("did:agent:one")
    registry = SourceRegistry()
    registry.register(_registration(agent))
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=log_store,
    )
    original_register = dispatcher._durable_store.register_runtime_owner
    registration_entered = asyncio.Event()
    allow_registration = asyncio.Event()
    initialization_task = None
    completion = None
    backend_closed = False

    async def block_registration(*args, **kwargs):
        registration_entered.set()
        await allow_registration.wait()
        return await original_register(*args, **kwargs)

    dispatcher._durable_store.register_runtime_owner = block_registration
    try:
        initialization_task = asyncio.create_task(dispatcher.initialize_durable_delivery())
        await asyncio.wait_for(registration_entered.wait(), timeout=1.0)

        dispatcher.shutdown()
        completion = dispatcher._durable_shutdown_completion
        assert completion is not None and not completion.done()

        allow_registration.set()
        await initialization_task
        await _assert_sync_shutdown_drained(backend, agent, dispatcher, completion)
        backend_closed = True
    finally:
        allow_registration.set()
        dispatcher._durable_store.register_runtime_owner = original_register
        if initialization_task is not None and not initialization_task.done():
            await initialization_task
        if not backend_closed:
            await _finish_sync_shutdown_test(backend, agent, dispatcher)


@pytest.mark.asyncio
async def test_shutdown_waits_for_admitted_dispatch_then_rejects_late_storage_calls(
    tmp_path,
):
    """A dispatch admitted before closure finishes before owner release.

    The persistence barrier makes this a real-SQLite race: shutdown has
    closed admission while the event transaction has not yet begun.  It must
    not release the owner or permit storage close until the admitted dispatch
    has committed and its lifecycle admission has drained.
    """
    from tests.utils.aiosqlite_workers import aiosqlite_worker

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "shutdown-admitted-dispatch.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    original_persist = dispatcher._durable_store.persist_signal
    persist_entered = asyncio.Event()
    allow_persist = asyncio.Event()
    dispatch_task = None
    shutdown_task = None
    backend_closed = False

    async def persist_after_shutdown_admission(*args, **kwargs):
        persist_entered.set()
        await allow_persist.wait()
        return await original_persist(*args, **kwargs)

    dispatcher._durable_store.persist_signal = persist_after_shutdown_admission
    try:
        await dispatcher.register_durable_consumer(consumer)
        dispatch_task = asyncio.create_task(
            dispatcher.dispatch_signal(
                _signal(agent_id=agent.did, message="admitted-before-shutdown"),
                source_event_id="admitted-before-shutdown",
            )
        )
        await asyncio.wait_for(persist_entered.wait(), timeout=1.0)

        shutdown_task = asyncio.create_task(dispatcher.shutdown_durable_delivery())
        await asyncio.sleep(0)
        assert not shutdown_task.done()
        assert dispatcher._durable_runtime_owner_registered is True

        # The close linearization point has passed.  None of these calls may
        # reach the real database while shutdown waits for the admitted write.
        await _assert_late_durable_calls_fail_safely(
            dispatcher, agent=agent, consumer=consumer
        )

        allow_persist.set()
        result = await dispatch_task
        assert result.status is Status.OK
        await shutdown_task

        owner = await backend.fetch_one(
            "SELECT stopped_at FROM durable_signal_runtime_owners "
            "WHERE agent_id = ? AND owner_id = ?",
            (agent.did, dispatcher._durable_delivery_owner),
        )
        assert owner is not None and owner[0] is not None
        assert dispatcher._durable_runtime_owner_registered is False
        assert dispatcher._transient_durable_handoffs == {}
        assert dispatcher._transient_durable_handoff_timers == {}
        assert dispatcher._post_commit_reservation_repairs == set()
        assert dispatcher._runtime_owner_heartbeat_timer is None
        assert all(task.done() for task in agent.tasks)
        assert await backend.fetch_val(
            "SELECT COUNT(*) FROM durable_signal_deliveries "
            "WHERE status = 'initial_reserved'"
        ) == 0

        # The lifecycle guard remains effective after the actual SQLite
        # connection is closed; a regression would now fail with a backend
        # connection error instead of the deliberate shutdown outcome.
        connection = backend._connection
        assert connection is not None
        worker = aiosqlite_worker(connection)
        await backend.close()
        backend_closed = True
        assert not worker.is_alive()
        await _assert_late_durable_calls_fail_safely(
            dispatcher, agent=agent, consumer=consumer
        )
    finally:
        allow_persist.set()
        dispatcher._durable_store.persist_signal = original_persist
        if dispatch_task is not None and not dispatch_task.done():
            await dispatch_task
        if shutdown_task is not None and not shutdown_task.done():
            await shutdown_task
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        if not backend_closed:
            await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "read_name, store_name, args",
    [
        ("has_unsettled_email_deliveries", "has_unsettled_email_deliveries", ()),
        ("get_legacy_email_settlement_event_id", "get_legacy_email_settlement_event_id", ("scope",)),
        ("get_email_delivery_for_source_events", "get_delivery_receipt_for_source_event", (("scope", "prior"),)),
    ],
    ids=["unsettled", "legacy-settlement", "scoped-delivery"],
)
async def test_shutdown_waits_for_admitted_email_ledger_read(tmp_path, monkeypatch, read_name, store_name, args):
    backend, agent, dispatcher = await _channel_dispatcher(tmp_path / "email-read.db", "did:test:email-read")
    store_read = getattr(dispatcher._durable_store, store_name)
    entered = asyncio.Event()
    release = asyncio.Event()
    shutdown = None

    async def blocked_read(**kwargs):
        entered.set()
        await release.wait()
        return await store_read(**kwargs)

    monkeypatch.setattr(dispatcher._durable_store, store_name, blocked_read)
    read = asyncio.create_task(getattr(dispatcher, read_name)(*args))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        shutdown = asyncio.create_task(dispatcher.shutdown_durable_delivery())
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(shutdown), 0.1)
        assert dispatcher._durable_shutdown
        assert not read.done()
    finally:
        release.set()
        await read
        if shutdown is not None:
            await shutdown
        else:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments, error",
    [
        ({"caller_identity": 42}, "caller_identity must be an opaque string"),
        (
            {"caller_identity": "explicit", "caller_identity_factory": lambda: "replacement"},
            "mutually exclusive",
        ),
    ],
    ids=["non-string", "explicit-and-factory"],
)
async def test_persist_signal_rejects_invalid_caller_identity_before_transaction(
    tmp_path, monkeypatch, arguments, error,
):
    backend, agent, dispatcher = await _dispatcher(tmp_path / "caller-validation.db", "did:test:caller")
    original = backend.transaction
    transactions = []

    def track_transaction(*args, **kwargs):
        transactions.append(True)
        return original(*args, **kwargs)

    try:
        with monkeypatch.context() as observe:
            observe.setattr(backend, "transaction", track_transaction)
            with pytest.raises(ValueError, match=error):
                await dispatcher._durable_store.persist_signal(
                    _signal(agent_id=agent.did, message="synthetic notice"),
                    agent_id=agent.did, source_event_id="synthetic", retention_days=1, **arguments,
                )
            assert not transactions
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_shutdown_serializes_an_inflight_runtime_owner_registration(tmp_path):
    """A registration that crosses shutdown is released before close returns."""
    backend = SQLiteBackend(str(tmp_path / "shutdown-owner-registration.db"))
    await backend.connect()
    log_store = SignalLogStore(backend)
    await log_store.initialize()
    agent = _Agent("did:agent:one")
    registry = SourceRegistry()
    registry.register(_registration(agent))
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=log_store,
    )
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    original_register = dispatcher._durable_store.register_runtime_owner
    registration_entered = asyncio.Event()
    allow_registration = asyncio.Event()
    initialization_task = None
    shutdown_task = None

    async def register_after_shutdown_admission(*args, **kwargs):
        registration_entered.set()
        await allow_registration.wait()
        return await original_register(*args, **kwargs)

    dispatcher._durable_store.register_runtime_owner = register_after_shutdown_admission
    try:
        initialization_task = asyncio.create_task(
            dispatcher.initialize_durable_delivery()
        )
        await asyncio.wait_for(registration_entered.wait(), timeout=1.0)

        shutdown_task = asyncio.create_task(dispatcher.shutdown_durable_delivery())
        await asyncio.sleep(0)
        assert not shutdown_task.done()

        # Closing admission blocks a concurrent public initialization as well
        # as a full durable API operation while the first registration owns its
        # pre-close admission.
        with pytest.raises(RuntimeError, match="shutting down"):
            await dispatcher.initialize_durable_delivery()
        await _assert_late_durable_calls_fail_safely(
            dispatcher, agent=agent, consumer=consumer
        )

        allow_registration.set()
        await initialization_task
        await shutdown_task

        owner = await backend.fetch_one(
            "SELECT stopped_at FROM durable_signal_runtime_owners "
            "WHERE agent_id = ? AND owner_id = ?",
            (agent.did, dispatcher._durable_delivery_owner),
        )
        assert owner is not None and owner[0] is not None
        assert dispatcher._durable_initialized is True
        assert dispatcher._durable_runtime_owner_registered is False
        assert dispatcher._runtime_owner_heartbeat_timer is None
        assert dispatcher._transient_durable_handoffs == {}
        assert dispatcher._post_commit_reservation_repairs == set()
    finally:
        allow_registration.set()
        dispatcher._durable_store.register_runtime_owner = original_register
        if initialization_task is not None and not initialization_task.done():
            await initialization_task
        if shutdown_task is not None and not shutdown_task.done():
            await shutdown_task
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_shutdown_drains_an_admitted_owner_heartbeat_before_release(tmp_path):
    """A queued heartbeat cannot revive the owner after teardown begins."""
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "shutdown-owner-heartbeat.db", "did:agent:one"
    )
    original_heartbeat = dispatcher._durable_store.retain_unretired_runtime_owner
    heartbeat_entered = asyncio.Event()
    allow_heartbeat = asyncio.Event()
    heartbeat_task = None
    shutdown_task = None

    async def heartbeat_after_shutdown_admission(*args, **kwargs):
        heartbeat_entered.set()
        await allow_heartbeat.wait()
        return await original_heartbeat(*args, **kwargs)

    dispatcher._durable_store.retain_unretired_runtime_owner = heartbeat_after_shutdown_admission
    try:
        heartbeat_task = asyncio.create_task(dispatcher._heartbeat_runtime_owner())
        await asyncio.wait_for(heartbeat_entered.wait(), timeout=1.0)

        shutdown_task = asyncio.create_task(dispatcher.shutdown_durable_delivery())
        await asyncio.sleep(0)
        assert not shutdown_task.done()

        allow_heartbeat.set()
        await heartbeat_task
        await shutdown_task

        owner = await backend.fetch_one(
            "SELECT stopped_at FROM durable_signal_runtime_owners "
            "WHERE agent_id = ? AND owner_id = ?",
            (agent.did, dispatcher._durable_delivery_owner),
        )
        assert owner is not None and owner[0] is not None

        # A timer callback that wins the event-loop turn after closure reaches
        # the same gate and cannot issue a write against closed storage.
        with pytest.raises(RuntimeError, match="shutting down"):
            await dispatcher._heartbeat_runtime_owner()
    finally:
        allow_heartbeat.set()
        dispatcher._durable_store.retain_unretired_runtime_owner = original_heartbeat
        if heartbeat_task is not None and not heartbeat_task.done():
            await heartbeat_task
        if shutdown_task is not None and not shutdown_task.done():
            await shutdown_task
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_shutdown_retry_survives_cancelled_caller(tmp_path):
    """Caller cancellation cannot strand the owned teardown task."""
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "shutdown-cancel-retry.db", "did:agent:one"
    )
    original_release = dispatcher._durable_store.release_initial_reservations
    release_entered = asyncio.Event()
    allow_release = asyncio.Event()
    shutdown_task = None

    async def block_release(*args, **kwargs):
        release_entered.set()
        await allow_release.wait()
        return await original_release(*args, **kwargs)

    dispatcher._durable_store.release_initial_reservations = block_release
    try:
        shutdown_task = asyncio.create_task(dispatcher.shutdown_durable_delivery())
        await asyncio.wait_for(release_entered.wait(), timeout=1.0)

        shutdown_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await shutdown_task

        # The caller was cancelled, not the dispatcher-owned cleanup.  A
        # retry must join it instead of re-raising a cached CancelledError.
        completion = dispatcher._durable_shutdown_completion
        assert completion is not None and not completion.done()
        assert dispatcher._durable_runtime_owner_registration_started is True

        allow_release.set()
        await dispatcher.shutdown_durable_delivery()

        owner = await backend.fetch_one(
            "SELECT stopped_at FROM durable_signal_runtime_owners "
            "WHERE agent_id = ? AND owner_id = ?",
            (agent.did, dispatcher._durable_delivery_owner),
        )
        assert owner is not None and owner[0] is not None
        assert dispatcher._durable_runtime_owner_registered is False
        assert dispatcher._durable_runtime_owner_registration_started is False
    finally:
        allow_release.set()
        dispatcher._durable_store.release_initial_reservations = original_release
        if shutdown_task is not None and not shutdown_task.done():
            await shutdown_task
        if dispatcher._durable_shutdown_completion is not None:
            await dispatcher.shutdown_durable_delivery()
        elif not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_shutdown_retry_restarts_after_release_failure(tmp_path):
    """A failed cleanup attempt remains retryable until owner release succeeds."""
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "shutdown-failure-retry.db", "did:agent:one"
    )
    original_release = dispatcher._durable_store.release_initial_reservations
    attempts = 0

    async def fail_once(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("injected owner-release failure")
        return await original_release(*args, **kwargs)

    dispatcher._durable_store.release_initial_reservations = fail_once
    try:
        with pytest.raises(RuntimeError, match="owner-release failure"):
            await dispatcher.shutdown_durable_delivery()
        failed_completion = dispatcher._durable_shutdown_completion
        assert failed_completion is not None and failed_completion.done()
        assert dispatcher._durable_runtime_owner_registration_started is True

        await dispatcher.shutdown_durable_delivery()
        assert attempts == 2
        assert dispatcher._durable_shutdown_completion is not failed_completion
        assert dispatcher._durable_runtime_owner_registered is False
        assert dispatcher._durable_runtime_owner_registration_started is False
    finally:
        dispatcher._durable_store.release_initial_reservations = original_release
        if dispatcher._durable_shutdown_completion is not None:
            try:
                await dispatcher.shutdown_durable_delivery()
            except RuntimeError:
                # The injected release failure remains observable above; this
                # cleanup branch is only for an assertion failure before retry.
                pass
        elif not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_queued_heartbeat_shutdown_rejection_is_harvested(tmp_path):
    """A timer callback queued before closure cannot leak an exception."""
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "shutdown-queued-heartbeat.db", "did:agent:one"
    )
    heartbeat_done = asyncio.Event()
    heartbeat_task = None
    try:
        # This invokes the same callback a heartbeat timer uses, then closes
        # admission before the newly-created task receives its first turn.
        dispatcher._start_runtime_owner_heartbeat()
        heartbeat_task = dispatcher._runtime_owner_heartbeat_task
        assert heartbeat_task is not None
        heartbeat_task.add_done_callback(lambda _task: heartbeat_done.set())
        dispatcher._durable_shutdown = True

        await asyncio.wait_for(heartbeat_done.wait(), timeout=1.0)
        assert heartbeat_task.done()
        # ``Task._log_traceback`` is set only while an exception has not been
        # retrieved. The dispatcher callback must harvest the expected gate
        # rejection before the production task tracker drops its reference.
        assert not heartbeat_task._log_traceback
    finally:
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        elif dispatcher._durable_shutdown_completion is None:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_shutdown_rejects_child_task_inherited_from_an_admitted_dispatch(tmp_path):
    """Child task context cannot turn a closed gate into nested admission."""
    backend = SQLiteBackend(str(tmp_path / "shutdown-inherited-child-task.db"))
    await backend.connect()
    log_store = SignalLogStore(backend)
    await log_store.initialize()
    agent = _Agent("did:agent:one")
    registry = SourceRegistry()
    child_created = asyncio.Event()
    allow_child = asyncio.Event()
    child_task = None

    async def register_after_parent_dispatch() -> None:
        await allow_child.wait()
        await dispatcher.register_durable_consumer(
            DurableConsumerRegistration(
                consumer_id="late-child",
                source="child.spawn",
                agent_id=agent.did,
            )
        )

    async def handler(_payload):
        nonlocal child_task
        child_task = asyncio.create_task(register_after_parent_dispatch())
        child_created.set()
        return {"handled": True}

    registry.register(
        SourceRegistration(
            name="child.spawn",
            schema=lambda payload: payload,
            default_mode=SignalMode.ACTION,
            allowed_modes=frozenset({SignalMode.ACTION}),
            handler=handler,
            trust=Trust.TRUSTED,
            log_redaction=RedactionPolicy(summarize=lambda _payload: "<redacted>"),
            retention_days=7,
        )
    )
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=log_store,
    )
    try:
        result = await dispatcher.dispatch_signal(
            Signal(
                source="child.spawn",
                kind="inbound",
                mode=SignalMode.ACTION,
                payload={},
                target_agent=agent.did,
            )
        )
        assert result.status is Status.OK
        await asyncio.wait_for(child_created.wait(), timeout=1.0)
        assert child_task is not None

        await dispatcher.shutdown_durable_delivery()
        allow_child.set()
        with pytest.raises(RuntimeError, match="shutting down"):
            await child_task

        # The inherited ContextVar must not allow a post-release consumer row.
        assert await backend.fetch_val(
            "SELECT COUNT(*) FROM durable_signal_consumers "
            "WHERE agent_id = ? AND consumer_id = ?",
            (agent.did, "late-child"),
        ) == 0
    finally:
        allow_child.set()
        if child_task is not None and not child_task.done():
            await child_task
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_shutdown_allows_child_with_completed_parent_admission(tmp_path):
    """A child may tear down after inheriting its completed parent's context.

    ``asyncio.create_task`` copies the dispatch admission ContextVar.  The
    copied tuple belongs to the completed parent task, not the child, so it
    must not prevent the child from owning shutdown and releasing the runtime
    owner.
    """
    backend = SQLiteBackend(str(tmp_path / "shutdown-inherited-completed-parent.db"))
    await backend.connect()
    log_store = SignalLogStore(backend)
    await log_store.initialize()
    agent = _Agent("did:agent:one")
    child_created = asyncio.Event()
    allow_child_shutdown = asyncio.Event()
    child_task = None

    async def shutdown_after_parent_dispatch() -> None:
        await allow_child_shutdown.wait()
        await dispatcher.shutdown_durable_delivery()

    async def handler(_payload):
        nonlocal child_task
        child_task = asyncio.create_task(shutdown_after_parent_dispatch())
        child_created.set()
        return {"handled": True}

    registry = SourceRegistry()
    registry.register(
        SourceRegistration(
            name="child.shutdown",
            schema=lambda payload: payload,
            default_mode=SignalMode.ACTION,
            allowed_modes=frozenset({SignalMode.ACTION}),
            handler=handler,
            trust=Trust.TRUSTED,
            log_redaction=RedactionPolicy(summarize=lambda _payload: "<redacted>"),
            retention_days=7,
        )
    )
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=log_store,
    )
    await dispatcher.initialize_durable_delivery()

    try:
        result = await dispatcher.dispatch_signal(
            Signal(
                source="child.shutdown",
                kind="inbound",
                mode=SignalMode.ACTION,
                payload={},
                target_agent=agent.did,
            )
        )
        assert result.status is Status.OK
        await asyncio.wait_for(child_created.wait(), timeout=1.0)
        assert child_task is not None

        # The parent dispatch has released its admission before the child
        # starts shutdown, but the child still inherited the stale ContextVar.
        allow_child_shutdown.set()
        await child_task

        owner = await backend.fetch_one(
            "SELECT stopped_at FROM durable_signal_runtime_owners "
            "WHERE agent_id = ? AND owner_id = ?",
            (agent.did, dispatcher._durable_delivery_owner),
        )
        assert owner is not None and owner[0] is not None
        assert dispatcher._durable_runtime_owner_registered is False
    finally:
        allow_child_shutdown.set()
        if child_task is not None and not child_task.done():
            await child_task
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_shutdown_drains_committed_reservation_repair_before_owner_release(tmp_path):
    """A committed volatile reservation cannot be dropped during shutdown."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "shutdown-committed-repair.db", "did:agent:one"
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    original_activate = dispatcher._durable_store.activate_initial_delivery
    original_abandon = dispatcher._durable_store.abandon_initial_reservation
    repair_entered = asyncio.Event()
    allow_repair = asyncio.Event()
    dispatch_task = None
    shutdown_task = None

    async def fail_after_committed_activation(**kwargs):
        await original_activate(**kwargs)
        raise RuntimeError("inject committed activation failure")

    async def block_committed_repair(**kwargs):
        repair_entered.set()
        await allow_repair.wait()
        return await original_abandon(**kwargs)

    dispatcher._durable_store.activate_initial_delivery = fail_after_committed_activation
    dispatcher._durable_store.abandon_initial_reservation = block_committed_repair
    try:
        await dispatcher.register_durable_consumer(consumer)
        dispatch_task = asyncio.create_task(
            dispatcher.dispatch_signal(
                _signal(agent_id=agent.did, message="must-repair-before-close"),
                source_event_id="must-repair-before-close",
            )
        )
        await asyncio.wait_for(repair_entered.wait(), timeout=1.0)
        assert dispatcher._post_commit_reservation_repairs

        shutdown_task = asyncio.create_task(dispatcher.shutdown_durable_delivery())
        await asyncio.sleep(0)
        assert not shutdown_task.done()

        allow_repair.set()
        result = await dispatch_task
        assert result.status is Status.FAILED
        await shutdown_task

        row = await backend.fetch_one(
            "SELECT status, lease_owner, lease_token, lease_expires_at "
            "FROM durable_signal_deliveries WHERE agent_id = ? "
            "AND consumer_id = ?",
            (agent.did, consumer.consumer_id),
        )
        assert row is not None
        assert row[0] == RETRY
        assert row[1:] == (None, None, None)
        assert await backend.fetch_val(
            "SELECT COUNT(*) FROM durable_signal_deliveries "
            "WHERE status = 'initial_reserved'"
        ) == 0
        assert dispatcher._transient_durable_handoffs == {}
        assert dispatcher._transient_durable_handoff_timers == {}
        assert dispatcher._post_commit_reservation_repairs == set()

        owner = await backend.fetch_one(
            "SELECT stopped_at FROM durable_signal_runtime_owners "
            "WHERE agent_id = ? AND owner_id = ?",
            (agent.did, dispatcher._durable_delivery_owner),
        )
        assert owner is not None and owner[0] is not None
    finally:
        allow_repair.set()
        dispatcher._durable_store.activate_initial_delivery = original_activate
        dispatcher._durable_store.abandon_initial_reservation = original_abandon
        if dispatch_task is not None and not dispatch_task.done():
            await dispatch_task
        if shutdown_task is not None and not shutdown_task.done():
            await shutdown_task
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_repeated_cancellation_releases_admission_without_waiting_on_lifecycle_lock(
    tmp_path,
):
    """An admitted dispatch cannot leak its count when cancellation repeats.

    The old release path awaited ``_durable_lifecycle_lock`` from its
    ``finally``.  The second cancellation below landed at exactly that await,
    leaving shutdown permanently blocked on a leaked admission.
    """
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "admission-release-cancellation.db", "did:agent:one"
    )
    original_append = dispatcher._store._append_original_outcome
    append_entered = asyncio.Event()
    allow_append = asyncio.Event()
    dispatch_task = None

    async def block_append(*args, **kwargs):
        append_entered.set()
        await allow_append.wait()
        return await original_append(*args, **kwargs)

    dispatcher._store._append_original_outcome = block_append
    try:
        dispatch_task = asyncio.create_task(
            dispatcher.dispatch_signal(
                _signal(agent_id=agent.did, message="cancelled-at-release"),
                source_event_id="cancelled-at-release",
            )
        )
        await asyncio.wait_for(append_entered.wait(), timeout=1.0)

        await dispatcher._durable_lifecycle_lock.acquire()
        dispatch_task.cancel()
        await asyncio.sleep(0)
        # This is harmless with synchronous release, but it interrupted the
        # old ``async with lifecycle_lock`` finalizer before it decremented.
        dispatch_task.cancel()
        allow_append.set()
        dispatcher._durable_lifecycle_lock.release()

        with pytest.raises(asyncio.CancelledError):
            await dispatch_task
        await asyncio.wait_for(dispatcher._drain_outcome_log_tasks(), timeout=1.0)
        assert dispatcher._durable_active_admissions == 0
        assert dispatcher._durable_admissions_drained.is_set()

        await asyncio.wait_for(dispatcher.shutdown_durable_delivery(), timeout=1.0)
        assert dispatcher._durable_runtime_owner_registered is False
    finally:
        allow_append.set()
        dispatcher._store._append_original_outcome = original_append
        if dispatcher._durable_lifecycle_lock.locked():
            dispatcher._durable_lifecycle_lock.release()
        if dispatch_task is not None and not dispatch_task.done():
            with suppress(asyncio.CancelledError):
                await dispatch_task
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_queued_outcome_log_cancellation_reconciles_its_admission(tmp_path):
    """A writer cancelled before its first turn cannot hold shutdown open."""
    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "queued-outcome-log-cancellation.db", "did:agent:one"
    )
    queued_log = None
    try:
        async with dispatcher._admit_durable_operation():
            dispatcher._success(
                _signal(agent_id=agent.did, message="never-written"),
                time.monotonic(),
                _registration(agent),
            )
            queued_log = next(iter(dispatcher._outcome_log_tasks))
            queued_log.cancel()

        await asyncio.wait_for(dispatcher._durable_admissions_drained.wait(), timeout=1.0)
        assert queued_log.done()
        assert dispatcher._durable_active_admissions == 0
        assert await backend.fetch_val("SELECT COUNT(*) FROM signal_log") == 0

        await asyncio.wait_for(dispatcher.shutdown_durable_delivery(), timeout=1.0)
    finally:
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_in_worker_outcome_log_cancellation_drains_before_sqlite_close(tmp_path):
    """A cancelled writer finishes its accepted SQLite append before close."""
    from tests.utils.aiosqlite_workers import aiosqlite_worker

    backend, agent, dispatcher = await _dispatcher(
        tmp_path / "in-worker-outcome-log-cancellation.db", "did:agent:one"
    )
    connection = backend._connection
    assert connection is not None
    worker = aiosqlite_worker(connection)
    original_append = dispatcher._store.append
    append_entered = asyncio.Event()
    allow_append = asyncio.Event()
    outcome_log = None
    shutdown_task = None

    async def block_append(*args, **kwargs):
        append_entered.set()
        await allow_append.wait()
        return await original_append(*args, **kwargs)

    dispatcher._store.append = block_append
    try:
        async with dispatcher._admit_durable_operation():
            dispatcher._success(
                _signal(agent_id=agent.did, message="must-finish-writing"),
                time.monotonic(),
                _registration(agent),
            )
            outcome_log = next(iter(dispatcher._outcome_log_tasks))
            await asyncio.wait_for(append_entered.wait(), timeout=1.0)
            outcome_log.cancel()
            await asyncio.sleep(0)
            assert not outcome_log.done()

        shutdown_task = asyncio.create_task(dispatcher.shutdown_durable_delivery())
        await asyncio.sleep(0)
        assert not shutdown_task.done()

        allow_append.set()
        with pytest.raises(asyncio.CancelledError):
            await outcome_log
        await asyncio.wait_for(shutdown_task, timeout=1.0)

        assert await backend.fetch_val("SELECT COUNT(*) FROM signal_log") == 1
        await backend.close()
        assert not worker.is_alive()
    finally:
        allow_append.set()
        dispatcher._store.append = original_append
        if outcome_log is not None and not outcome_log.done():
            with suppress(asyncio.CancelledError):
                await outcome_log
        if shutdown_task is not None and not shutdown_task.done():
            await shutdown_task
        if not dispatcher._durable_shutdown:
            await dispatcher.shutdown_durable_delivery()
        if backend._connection is not None:
            await backend.close()


class _LifecycleAgent(RequestLifecycleMixin, _Agent):
    """Minimal production-shaped agent for Stop/durable-settlement races."""

    def __init__(self, did: str):
        super().__init__(did)
        self.process_started = asyncio.Event()
        self.allow_process_completion = asyncio.Event()
        self.process_error: BaseException | None = None
        self._current_request_id = None
        self._active_request_ids: set[str] = set()
        self._active_request_counts: dict[str, int] = {}
        self._active_request_generations: dict[str, int] = {}
        self._next_request_generation = 0
        self._active_request_started_at: dict[str, float] = {}
        self._cancelled_requests: set[str] = set()
        self._cancelled_request_generations: set[tuple[str, int]] = set()
        self._self_fenced_request_generations: set[tuple[str, int]] = set()
        self._pending_request_cancellations: dict[str, float] = {}
        self._request_completion_events: dict[tuple[str, int], asyncio.Future] = {}
        self._request_operation_tasks: dict[
            tuple[str, int], set[asyncio.Task]
        ] = {}

    @bind_async_invocation("invocation_id", track_request_lifecycle=True)
    async def process_input(
        self,
        prompt: str,
        *,
        invocation_id: str | None = None,
        **_kwargs,
    ) -> str:
        self.process_started.set()
        await self.allow_process_completion.wait()
        if self.process_error is not None:
            raise self.process_error
        return prompt


@pytest.mark.asyncio
async def test_acknowledged_stop_terminalizes_durable_cognition(tmp_path):
    """A stopped turn cannot be resurrected under a retry's fresh UUID."""

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "stopped-cognition-terminal.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    stopped_turn = AsyncMock(
        side_effect=InvocationCancelledError("agent-wide Stop was acknowledged")
    )
    agent.process_input = stopped_turn
    source_event_id = "telegram:update:stopped-cognition"
    try:
        await dispatcher.register_durable_consumer(consumer)
        initial = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "stopped-cognition"),
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        result = await initial.wait()
        [delivery] = await dispatcher.list_durable_deliveries()

        assert result.status is Status.COALESCED
        assert result.error is not None
        assert result.error.startswith("stop_acknowledged:")
        assert delivery.status == TERMINAL_ACKABLE
        assert delivery.attempts == 1

        dispatcher._coalescing.reset()
        retry = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "stopped-cognition"),
            source_event_id=source_event_id,
            consumer_id=consumer.consumer_id,
        )
        assert (
            await retry.wait_for_durable_admission()
        ).disposition is DurableAdmissionDisposition.TERMINAL
        assert (await retry.wait()).status is Status.COALESCED
        stopped_turn.assert_awaited_once()
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("terminalization_succeeds", (True, False))
async def test_stop_completion_waits_for_durable_cognition_terminalization(
    tmp_path,
    monkeypatch,
    terminalization_succeeds,
):
    """STOPPED cannot commit while the cancelled delivery remains retryable."""

    backend = SQLiteBackend(str(tmp_path / "stop-before-terminal-nack.db"))
    await backend.connect()
    store = SignalLogStore(backend)
    await store.initialize()
    agent = _LifecycleAgent("did:agent:one")
    registry = SourceRegistry()
    registry.register(build_channel_message_registration())
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=store,
    )
    await dispatcher.initialize_durable_delivery()
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    terminalization_started = asyncio.Event()
    allow_terminalization = asyncio.Event()
    original_nack = dispatcher.nack_durable_delivery

    async def delayed_terminal_nack(*args, **kwargs):
        if kwargs.get("terminal") is True:
            terminalization_started.set()
            await allow_terminalization.wait()
            if not terminalization_succeeds:
                raise RuntimeError("terminal NACK unavailable")
        return await original_nack(*args, **kwargs)

    monkeypatch.setattr(dispatcher, "nack_durable_delivery", delayed_terminal_nack)
    completion = None
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "stop-terminal-order"),
            source_event_id="telegram:update:stop-terminal-order",
            consumer_id=consumer.consumer_id,
        )
        await asyncio.wait_for(
            agent.process_started.wait(), timeout=_HANG_GUARD_SECONDS
        )
        assert agent._active_request_ids == {handle.signal_id}
        request_id = handle.signal_id
        assert agent.cancel_current_request(request_id) is True
        completion = asyncio.create_task(
            agent.wait_for_request_completion(request_id)
        )

        await asyncio.wait_for(
            terminalization_started.wait(), timeout=_HANG_GUARD_SECONDS
        )
        assert completion.done() is False

        allow_terminalization.set()
        assert (
            await asyncio.wait_for(completion, timeout=_HANG_GUARD_SECONDS)
            is (
                RequestCompletionDisposition.COMPLETED
                if terminalization_succeeds
                else RequestCompletionDisposition.ABANDONED
            )
        )
        assert (await handle.wait()).status is (
            Status.COALESCED if terminalization_succeeds else Status.FAILED
        )
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.status == (
            TERMINAL_ACKABLE if terminalization_succeeds else FAILED
        )
        # Failed Stop settlement is non-ACKable, but never replayable or left
        # on an expiring lease after its original physical route has ended.
        assert delivery.lease_expires_at is None
    finally:
        allow_terminalization.set()
        # A turn this test never stopped would otherwise hold shutdown until
        # its next lease renewal fails, up to 20s later.
        agent.allow_process_completion.set()
        if completion is not None and not completion.done():
            completion.cancel()
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "settlement_case",
        "expected_result_status",
        "expected_delivery_status",
    ),
    (
        pytest.param(
            "ack_committed",
            Status.OK,
            ACKNOWLEDGED,
            id="normal-ack-committed",
        ),
        pytest.param(
            "ack_rejected",
            Status.FAILED,
            RETRY,
            id="normal-ack-rejected",
        ),
        pytest.param(
            "ordinary_nack",
            Status.FAILED,
            RETRY,
            id="ordinary-nack",
        ),
    ),
)
async def test_late_stop_cannot_claim_completed_cognition_during_settlement(
    tmp_path,
    monkeypatch,
    settlement_case,
    expected_result_status,
    expected_delivery_status,
):
    """A settlement-only owner cannot turn completed effects into STOPPED.

    Together with the active-cancellation test above, the parameter table is
    the durable settlement race matrix: successful terminal NACK is the sole
    cancelled path allowed to complete; failed terminal NACK and every late
    Stop over normal ACK/ordinary NACK remain indeterminate.
    """

    backend = SQLiteBackend(
        str(tmp_path / f"late-stop-during-{settlement_case}.db")
    )
    await backend.connect()
    store = SignalLogStore(backend)
    await store.initialize()
    agent = _LifecycleAgent("did:agent:one")
    registry = SourceRegistry()
    registry.register(build_channel_message_registration())
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=store,
    )
    await dispatcher.initialize_durable_delivery()
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    settlement_started = asyncio.Event()
    allow_settlement = asyncio.Event()
    original_ack = dispatcher.ack_durable_delivery
    original_nack = dispatcher.nack_durable_delivery

    async def delayed_ack(*args, **kwargs):
        settlement_started.set()
        await allow_settlement.wait()
        if settlement_case == "ack_rejected":
            return False
        return await original_ack(*args, **kwargs)

    async def delayed_nack(*args, **kwargs):
        if kwargs.get("terminal") is not True:
            settlement_started.set()
            await allow_settlement.wait()
        return await original_nack(*args, **kwargs)

    if settlement_case == "ordinary_nack":
        agent.process_error = RuntimeError("ordinary cognition failure")
        monkeypatch.setattr(dispatcher, "nack_durable_delivery", delayed_nack)
    else:
        monkeypatch.setattr(dispatcher, "ack_durable_delivery", delayed_ack)
    completion = None
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, f"late-stop-during-{settlement_case}"),
            source_event_id=f"telegram:update:late-stop-during-{settlement_case}",
            consumer_id=consumer.consumer_id,
        )
        await asyncio.wait_for(
            agent.process_started.wait(), timeout=_HANG_GUARD_SECONDS
        )
        agent.allow_process_completion.set()
        await asyncio.wait_for(
            settlement_started.wait(), timeout=_HANG_GUARD_SECONDS
        )

        request_id = handle.signal_id
        assert agent.cancel_current_request(request_id) is True
        completion = asyncio.create_task(
            agent.wait_for_request_completion(request_id)
        )
        assert completion.done() is False

        allow_settlement.set()
        assert (
            await asyncio.wait_for(completion, timeout=_HANG_GUARD_SECONDS)
            is RequestCompletionDisposition.ABANDONED
        )
        assert (await handle.wait()).status is expected_result_status
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.status == expected_delivery_status
    finally:
        allow_settlement.set()
        agent.allow_process_completion.set()
        if completion is not None and not completion.done():
            completion.cancel()
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_cancelled_durable_settlement_abandons_lifecycle_generation(
    tmp_path,
    monkeypatch,
):
    """Owner cancellation without a durable verdict is never completion."""

    backend = SQLiteBackend(str(tmp_path / "cancelled-settlement-owner.db"))
    await backend.connect()
    store = SignalLogStore(backend)
    await store.initialize()
    agent = _LifecycleAgent("did:agent:one")
    registry = SourceRegistry()
    registry.register(build_channel_message_registration())
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=OrderedLockManager(),
        store=store,
    )
    await dispatcher.initialize_durable_delivery()
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    ack_started = asyncio.Event()
    allow_ack = asyncio.Event()

    async def delayed_ack(*_args, **_kwargs):
        ack_started.set()
        await allow_ack.wait()
        return True

    monkeypatch.setattr(dispatcher, "ack_durable_delivery", delayed_ack)
    handle = None
    try:
        await dispatcher.register_durable_consumer(consumer)
        handle = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "cancelled-settlement-owner"),
            source_event_id="telegram:update:cancelled-settlement-owner",
            consumer_id=consumer.consumer_id,
        )
        await asyncio.wait_for(
            agent.process_started.wait(), timeout=_HANG_GUARD_SECONDS
        )
        agent.allow_process_completion.set()
        await asyncio.wait_for(ack_started.wait(), timeout=_HANG_GUARD_SECONDS)

        request_id = handle.signal_id
        handle.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await handle.wait()
        assert (
            await agent.wait_for_request_completion(request_id)
            is RequestCompletionDisposition.ABANDONED
        )
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.status == RETRY and delivery.lease_expires_at is None
    finally:
        allow_ack.set()
        if handle is not None and not handle.task.done():
            handle.task.cancel()
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_infrastructure_self_fence_keeps_durable_cognition_retryable(
    tmp_path,
):
    """Lease loss is not durable evidence that an operator requested Stop."""

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "self-fenced-cognition-retries.db", "did:agent:one"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    agent.process_input = AsyncMock(
        side_effect=InvocationSelfFencedError(
            "distributed Stop owner self-fenced after lease loss"
        )
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        initial = await dispatcher.enqueue_durable_cognition(
            _channel_signal(agent.did, "self-fenced-cognition"),
            source_event_id="telegram:update:self-fenced-cognition",
            consumer_id=consumer.consumer_id,
        )
        result = await initial.wait()
        [delivery] = await dispatcher.list_durable_deliveries()

        assert result.status is Status.FAILED
        assert delivery.status == RETRY
        assert delivery.attempts == 1
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("first_outcome", ("ack", "nack"))
async def test_recovery_drainer_releases_each_delivery_settlement_owner(
    tmp_path,
    first_outcome,
):
    """A later wedged recovery cannot keep an earlier attempt Stop-active.

    The two cases cover the recovered-delivery settlement matrix: both a
    successful ACK and an ordinary retry NACK end the first attempt's lifecycle
    before the drainer advances to its second delivery.
    """

    path = tmp_path / f"recovery-settlement-owner-{first_outcome}.db"
    backend_a, agent_a, dispatcher_a = await _channel_dispatcher(
        path, "did:agent:recovery-settlement"
    )
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent_a.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )

    async def leave_for_recovery(_prompt: str):
        raise RuntimeError("seed retry for restarted dispatcher")

    agent_a.process_input = leave_for_recovery
    try:
        await dispatcher_a.register_durable_consumer(consumer)
        for ordinal in ("first", "second"):
            handle = await dispatcher_a.enqueue_durable_cognition(
                _channel_signal(agent_a.did, f"recovery-owner-{ordinal}"),
                source_event_id=f"telegram:update:recovery-owner:{ordinal}",
                consumer_id=consumer.consumer_id,
            )
            assert (await handle.wait()).status is Status.FAILED
    finally:
        await dispatcher_a.shutdown_durable_delivery()
        await _close(backend_a, agent_a)

    backend_b = SQLiteBackend(str(path))
    await backend_b.connect()
    store_b = SignalLogStore(backend_b)
    await store_b.initialize()
    agent_b = _LifecycleAgent("did:agent:recovery-settlement")
    registry_b = SourceRegistry()
    registry_b.register(build_channel_message_registration())
    dispatcher_b = SignalDispatcher(
        agent=agent_b,
        registry=registry_b,
        lock_manager=OrderedLockManager(),
        store=store_b,
    )
    await dispatcher_b.initialize_durable_delivery()
    second_started = asyncio.Event()
    release_second = asyncio.Event()
    recovered_invocations: list[str] = []

    async def recover_in_order(
        _prompt: str,
        *,
        invocation_id: str | None = None,
        **_kwargs,
    ):
        assert invocation_id is not None
        recovered_invocations.append(invocation_id)
        if len(recovered_invocations) == 1:
            if first_outcome == "nack":
                raise RuntimeError("first recovered delivery remains retryable")
            return "first recovered delivery acknowledged"
        second_started.set()
        await release_second.wait()
        return "second recovered delivery acknowledged"

    agent_b.process_input = recover_in_order
    try:
        await dispatcher_b.register_durable_consumer(consumer)
        await dispatcher_b.start_durable_cognition_consumer(consumer.consumer_id)
        await asyncio.wait_for(second_started.wait(), timeout=2)

        first_invocation, second_invocation = recovered_invocations
        assert agent_b.cancel_current_request(first_invocation) is False
        assert agent_b._active_request_ids == {second_invocation}
    finally:
        release_second.set()
        await dispatcher_b.shutdown_durable_delivery()
        await _close(backend_b, agent_b)


async def _volatile_unclaimed_delivery(tmp_path, name):
    """One EPHEMERAL delivery whose first lease is still the emitter's."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _dispatcher(tmp_path / f"{name}.db", "did:agent:one")
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id="workflow-wait", source="provider.message", agent_id=agent.did
    )
    await dispatcher.register_durable_consumer(consumer)
    result = await dispatcher.dispatch_signal(
        _signal(agent_id=agent.did, message=f"{name}-secret@example.com"),
        source_event_id=name,
    )
    assert result.status is Status.OK
    (reserved,) = await dispatcher.list_durable_deliveries()
    assert reserved.status == LEASED
    assert reserved.lease_owner == dispatcher._durable_delivery_owner
    return backend, agent, dispatcher, consumer, reserved


def _expire_handoff(dispatcher, delivery_id):
    handoff = dispatcher._transient_durable_handoffs[delivery_id]
    handoff.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    return handoff


@pytest.mark.asyncio
async def test_expired_unclaimed_first_lease_is_released_to_marker_retry(tmp_path):
    """#3370: the emitter's first lease expired before any worker claimed it.
    Its raw payload must go, but the row must not stay leased to a live owner
    that claim recovery never reclaims — the next claim receives it as
    marker-only retry work."""
    from kestrel_sovereign.signals.durable import EXPIRED_INITIAL_HANDOFF_ERROR

    backend, agent, dispatcher, consumer, reserved = await _volatile_unclaimed_delivery(
        tmp_path, "expired-first-lease"
    )
    try:
        handoff = _expire_handoff(dispatcher, reserved.delivery_id)
        dispatcher._expire_transient_durable_handoff(
            reserved.delivery_id, handoff.expires_at
        )
        assert reserved.delivery_id not in dispatcher._transient_durable_handoffs
        assert dispatcher._expired_initial_handoffs == {
            reserved.delivery_id: (consumer.consumer_id, reserved.lease_token)
        }

        assert await dispatcher._release_expired_initial_handoffs() == 1
        (released,) = await dispatcher.list_durable_deliveries()
        assert released.status == RETRY
        assert released.lease_owner is None and released.lease_token is None
        assert released.attempts == 0
        assert released.last_error == EXPIRED_INITIAL_HANDOFF_ERROR
        assert dispatcher._expired_initial_handoffs == {}

        claimed = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="late-worker"
        )
        assert claimed is not None
        assert claimed.delivery_id == reserved.delivery_id
        assert claimed.event.payload == {"_privacy_gated": "none"}
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_claim_releases_an_expired_first_lease_it_discards(tmp_path):
    """The claim path itself discards expired sidecars; it must release their
    rows before claiming, or a late claim returns nothing forever."""
    backend, agent, dispatcher, consumer, reserved = await _volatile_unclaimed_delivery(
        tmp_path, "claim-discards-expired"
    )
    try:
        _expire_handoff(dispatcher, reserved.delivery_id)

        claimed = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="late-worker"
        )
        assert claimed is not None
        assert claimed.event.payload == {"_privacy_gated": "none"}
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_exact_event_claim_releases_an_expired_first_lease(tmp_path):
    backend, agent, dispatcher, consumer, reserved = await _volatile_unclaimed_delivery(
        tmp_path, "event-claim-expired"
    )
    try:
        _expire_handoff(dispatcher, reserved.delivery_id)

        claimed = await dispatcher.claim_durable_delivery_for_event(
            consumer_id=consumer.consumer_id,
            event_id=reserved.event_id,
            executor_id="late-worker",
        )
        assert claimed is not None
        assert claimed.delivery_id == reserved.delivery_id
        assert claimed.event.payload == {"_privacy_gated": "none"}
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("exact_event", (False, True))
async def test_failed_first_lease_transfer_is_released_on_the_next_claim(
    tmp_path, monkeypatch, exact_event
):
    """The store can see the first lease as expired before this process's
    sidecar timer does. The refused transfer must still release the row.

    The exact-event claim reads its event's fate from the released row in
    the same call (#3283); a poll finds it on its next claim."""
    backend, agent, dispatcher, consumer, reserved = await _volatile_unclaimed_delivery(
        tmp_path, f"failed-transfer-{exact_event}"
    )
    store = dispatcher._durable_store
    real_now = store.now_utc

    async def claim():
        if exact_event:
            return await dispatcher.claim_durable_delivery_for_event(
                consumer_id=consumer.consumer_id,
                event_id=reserved.event_id,
                executor_id="late-worker",
            )
        return await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="late-worker"
        )

    try:
        monkeypatch.setattr(
            store, "now_utc", lambda: real_now() + timedelta(hours=1)
        )
        refused = await claim()
        assert reserved.delivery_id not in dispatcher._transient_durable_handoffs
        if exact_event:
            assert reserved.delivery_id not in dispatcher._expired_initial_handoffs
            assert refused is not None
            assert refused.delivery_id == reserved.delivery_id
            assert refused.event.payload == {"_privacy_gated": "none"}
            return
        assert refused is None
        assert reserved.delivery_id in dispatcher._expired_initial_handoffs
        monkeypatch.setattr(store, "now_utc", real_now)

        claimed = await claim()
        assert claimed is not None
        assert claimed.event.payload == {"_privacy_gated": "none"}
    finally:
        monkeypatch.setattr(store, "now_utc", real_now)
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_expired_first_lease_release_failure_is_retried(tmp_path, monkeypatch):
    """A storage error must not drop the only capability that can release the
    row; the next claim retries it."""
    backend, agent, dispatcher, consumer, reserved = await _volatile_unclaimed_delivery(
        tmp_path, "release-failure"
    )
    store = dispatcher._durable_store
    real_abandon = store.abandon_initial_reservation

    async def unavailable(**kwargs):
        raise RuntimeError("ledger unavailable")

    try:
        _expire_handoff(dispatcher, reserved.delivery_id)
        monkeypatch.setattr(store, "abandon_initial_reservation", unavailable)
        assert await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="late-worker"
        ) is None
        assert reserved.delivery_id in dispatcher._expired_initial_handoffs

        monkeypatch.setattr(store, "abandon_initial_reservation", real_abandon)
        claimed = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="late-worker"
        )
        assert claimed is not None
        assert dispatcher._expired_initial_handoffs == {}
    finally:
        monkeypatch.setattr(store, "abandon_initial_reservation", real_abandon)
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_transferred_first_lease_is_not_released_when_its_sidecar_expires(
    tmp_path,
):
    """Once a worker holds the lease, the emitter's capability is spent:
    expiring the payload sidecar must not take the worker's lease away."""
    backend, agent, dispatcher, consumer, reserved = await _volatile_unclaimed_delivery(
        tmp_path, "transferred"
    )
    try:
        claimed = await dispatcher.claim_durable_delivery(
            consumer_id=consumer.consumer_id, executor_id="prompt-worker"
        )
        assert claimed is not None
        handoff = _expire_handoff(dispatcher, claimed.delivery_id)
        dispatcher._expire_transient_durable_handoff(
            claimed.delivery_id, handoff.expires_at
        )
        assert dispatcher._expired_initial_handoffs == {}
        assert await dispatcher._release_expired_initial_handoffs() == 0

        (held,) = await dispatcher.list_durable_deliveries()
        assert held.status == LEASED
        assert held.lease_owner == "prompt-worker"
        assert held.lease_token == claimed.lease_token
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ("heartbeat", "retention_purge"))
async def test_release_of_expired_first_lease_wakes_an_idle_drainer(
    tmp_path, trigger
):
    """#3370: the durable cognition drainer scanned while the first lease was
    still the emitter's and exited. When the owner heartbeat (or the retention
    sweep) releases that lease to retry, the delivery must be processed
    without another event."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / f"release-wakes-{trigger}.db",
        "did:agent:heartbeat-release-wakes",
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    try:
        await dispatcher.register_durable_consumer(consumer)
        live = _channel_signal(agent.did, "heartbeat-release")
        # The retry carries only the privacy marker; recover the envelope the
        # way sources with an authoritative store do.
        agent.rehydrate_durable_cognition_signal = (
            lambda event, *, dispatch_signal: live
        )
        agent.durable_rehydratable_sources = frozenset({"channel.message"})
        result = await dispatcher.dispatch_signal(
            live, source_event_id="telegram:update:heartbeat-release"
        )
        assert result.status is Status.OK
        (reserved,) = await dispatcher.list_durable_deliveries()
        assert reserved.status == LEASED
        assert reserved.lease_owner == dispatcher._durable_delivery_owner

        # The drainer sees no claimable row while the emitter holds it.
        await dispatcher.start_durable_cognition_consumer(consumer.consumer_id)
        drainer = dispatcher._durable_cognition_drainers.get(consumer.consumer_id)
        if drainer is not None:
            await asyncio.wait_for(drainer, timeout=1.0)
        assert consumer.consumer_id not in dispatcher._durable_cognition_drainers
        assert consumer.consumer_id not in dispatcher._durable_cognition_drain_timers

        agent.process_input = AsyncMock(return_value="resumed")
        _expire_handoff(dispatcher, reserved.delivery_id)
        if trigger == "heartbeat":
            await dispatcher._heartbeat_runtime_owner()
        else:
            await dispatcher.purge_expired_durable_deliveries()

        for _ in range(200):
            (delivery,) = await dispatcher.list_durable_deliveries()
            if delivery.status == ACKNOWLEDGED:
                break
            await asyncio.sleep(0.01)
        assert delivery.status == ACKNOWLEDGED
        agent.process_input.assert_awaited_once()
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("observe_after_retry", [False, True], ids=["before-retry", "after-retry"])
async def test_committed_then_raised_release_still_wakes_the_idle_drainer(
    tmp_path, monkeypatch, observe_after_retry
):
    """#3372: the expired first lease's release committed its RETRY update
    and then raised. The started drainer must be woken rather than leaving
    the retry parked until unrelated work arrives, and the later retry
    whose compare-and-set finds no row under the token retires the
    capability."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "committed-then-raised.db",
        "did:agent:committed-then-raised",
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    store = dispatcher._durable_store
    real_abandon = store.abandon_initial_reservation
    outcomes = []
    retry_entered, allow_retry, first_fault = (asyncio.Event() for _ in range(3))
    attempts = 0
    if observe_after_retry:
        allow_retry.set()

    async def commit_then_raise_once(**kwargs):
        nonlocal attempts
        attempts += 1
        first = attempts == 1
        if not first:
            await first_fault.wait()
            retry_entered.set()
            # Hold only the later native CAS, before it runs. Both observation
            # orders keep the original commit, error and actual retry result.
            await allow_retry.wait()
        abandoned = await real_abandon(**kwargs)
        outcomes.append(abandoned)
        if first:
            first_fault.set()
            raise RuntimeError("connection lost after commit")
        return abandoned

    try:
        await dispatcher.register_durable_consumer(consumer)
        live = _channel_signal(agent.did, "committed-then-raised")
        agent.rehydrate_durable_cognition_signal = (
            lambda event, *, dispatch_signal: live
        )
        agent.durable_rehydratable_sources = frozenset({"channel.message"})
        result = await dispatcher.dispatch_signal(
            live, source_event_id="telegram:update:committed-then-raised"
        )
        assert result.status is Status.OK
        (reserved,) = await dispatcher.list_durable_deliveries()
        assert reserved.status == LEASED

        await dispatcher.start_durable_cognition_consumer(consumer.consumer_id)
        drainer = dispatcher._durable_cognition_drainers.get(consumer.consumer_id)
        if drainer is not None:
            await asyncio.wait_for(drainer, timeout=1.0)
        assert consumer.consumer_id not in dispatcher._durable_cognition_drainers

        agent.process_input = AsyncMock(return_value="resumed")
        monkeypatch.setattr(store, "abandon_initial_reservation", commit_then_raise_once)
        _expire_handoff(dispatcher, reserved.delivery_id)

        await dispatcher._heartbeat_runtime_owner()
        if observe_after_retry:
            await asyncio.wait_for(retry_entered.wait(), timeout=1.0)
            drainer = dispatcher._durable_cognition_drainers.get(consumer.consumer_id)
            if drainer is not None:
                await asyncio.wait_for(drainer, timeout=1.0)
            assert outcomes == [True, False]
            assert reserved.delivery_id not in dispatcher._expired_initial_handoffs
            assert reserved.delivery_id not in dispatcher._faulted_initial_handoff_releases
        else:
            assert outcomes == [True]
            assert reserved.delivery_id in dispatcher._expired_initial_handoffs
            assert reserved.delivery_id in dispatcher._faulted_initial_handoff_releases
            allow_retry.set()

        for _ in range(200):
            (delivery,) = await dispatcher.list_durable_deliveries()
            if delivery.status == ACKNOWLEDGED:
                break
            await asyncio.sleep(0.01)
        assert delivery.status == ACKNOWLEDGED
        agent.process_input.assert_awaited_once()

        await dispatcher._heartbeat_runtime_owner()
        assert outcomes == [True, False]
        assert dispatcher._expired_initial_handoffs == {}
        assert dispatcher._faulted_initial_handoff_releases == set()
    finally:
        first_fault.set()
        allow_retry.set()
        monkeypatch.setattr(store, "abandon_initial_reservation", real_abandon)
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


@pytest.mark.asyncio
async def test_concurrent_release_miss_before_commit_then_raise_still_wakes_drainer(
    tmp_path, monkeypatch
):
    """#3372: two releases race on one expired first lease. The first commits
    the RETRY update; the second's compare-and-set then misses and drops the
    capability; only afterwards does the first raise. No later retry exists,
    so the faulting release itself must wake the started drainer."""
    from kestrel_sovereign.privacy import get_privacy_preset

    backend, agent, dispatcher = await _channel_dispatcher(
        tmp_path / "concurrent-release.db",
        "did:agent:concurrent-release",
    )
    agent.privacy_config = get_privacy_preset("ephemeral")
    consumer = DurableConsumerRegistration(
        consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        source="channel.message",
        agent_id=agent.did,
        correlation_selector=(
            f"payload.{DURABLE_COGNITION_MARKER}="
            f"{DURABLE_COGNITION_MARKER_VALUE}"
        ),
        max_attempts=0,
    )
    store = dispatcher._durable_store
    real_abandon = store.abandon_initial_reservation
    committed = asyncio.Event()
    second_finished = asyncio.Event()
    outcomes = []

    async def commit_yield_then_raise_first(**kwargs):
        abandoned = await real_abandon(**kwargs)
        outcomes.append(abandoned)
        if len(outcomes) == 1:
            committed.set()
            await second_finished.wait()
            raise RuntimeError("connection lost after commit")
        second_finished.set()
        return abandoned

    try:
        await dispatcher.register_durable_consumer(consumer)
        live = _channel_signal(agent.did, "concurrent-release")
        agent.rehydrate_durable_cognition_signal = (
            lambda event, *, dispatch_signal: live
        )
        agent.durable_rehydratable_sources = frozenset({"channel.message"})
        result = await dispatcher.dispatch_signal(
            live, source_event_id="telegram:update:concurrent-release"
        )
        assert result.status is Status.OK
        (reserved,) = await dispatcher.list_durable_deliveries()
        assert reserved.status == LEASED

        await dispatcher.start_durable_cognition_consumer(consumer.consumer_id)
        drainer = dispatcher._durable_cognition_drainers.get(consumer.consumer_id)
        if drainer is not None:
            await asyncio.wait_for(drainer, timeout=1.0)
        assert consumer.consumer_id not in dispatcher._durable_cognition_drainers

        agent.process_input = AsyncMock(return_value="resumed")
        monkeypatch.setattr(
            store, "abandon_initial_reservation", commit_yield_then_raise_first
        )
        _expire_handoff(dispatcher, reserved.delivery_id)
        dispatcher._discard_expired_transient_durable_handoffs()
        assert reserved.delivery_id in dispatcher._expired_initial_handoffs

        first = asyncio.create_task(dispatcher._release_expired_initial_handoffs())
        await asyncio.wait_for(committed.wait(), timeout=1.0)
        assert await dispatcher._release_expired_initial_handoffs() == 0
        assert await asyncio.wait_for(first, timeout=1.0) == 0
        assert outcomes == [True, False]
        assert dispatcher._expired_initial_handoffs == {}
        assert dispatcher._faulted_initial_handoff_releases == set()

        for _ in range(200):
            (delivery,) = await dispatcher.list_durable_deliveries()
            if delivery.status == ACKNOWLEDGED:
                break
            await asyncio.sleep(0.01)
        assert delivery.status == ACKNOWLEDGED
        agent.process_input.assert_awaited_once()
    finally:
        monkeypatch.setattr(store, "abandon_initial_reservation", real_abandon)
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)
