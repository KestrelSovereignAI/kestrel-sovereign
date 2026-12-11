"""A self-fenced A2A wake is redelivered and reaches cognition again (#4091).

Real partial Agent, real native A2A task, the real SignalDispatcher and its
resident drainer, on SQLite and PostgreSQL. The first turn is self-fenced the
way the Distributed Stop owner fences it: ``self_fence_current_request``.

In production (#4081) the owner fenced because database writes were slow, and
the fenced turn's own bounded terminal journal write could not commit either:
its operation stayed OPEN. ``BlockedTerminalWrite`` reproduces that by holding
the journal's operation row from another connection until the terminal write
has passed its deadline. Without it the fenced turn closes its operation, which
is the CLOSED case: refused, because only OPEN operations are re-admitted.
"""

import asyncio
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from types import MethodType, SimpleNamespace

import pytest
from kestrel_sdk.resources import ResourceConflict

from kestrel_sovereign.agent.invocation import request_provenance
from kestrel_sovereign.signals import (
    DurableConsumerRegistration, OrderedLockManager, SignalDispatcher,
    SignalLogStore, SourceRegistry,
)
from kestrel_sovereign.signals.sources import a2a_task_submitted, channels
from kestrel_sovereign.signals.sources.a2a_task_submitted import (
    build_signal_for_submitted_task, submitted_input_identity,
)
from kestrel_sovereign.tool_effect_store import ToolEffectReadmissionRefused
from kestrel_sovereign.tools.effect_journal import (
    current_tool_effect_turn, logical_operation_key,
)
from tests.unit.test_tool_effect_execution import execute_tool_effect
from tests.unit.test_a2a_native_task_manager import request
from tests.unit.test_durable_signal_delivery import _channel_signal
from tests.unit.test_tool_effect_invocation import governed


pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(60)]

SUBMITTED = a2a_task_submitted.DURABLE_COGNITION_CONSUMER_ID
RECONCILE = "tool_effect_reconciliation_required"


class BlockedTerminalWrite:
    """Hold the journal's operation row until the fenced terminal write times out.

    ``fenced_turns`` is how many turns are fenced with a blocked terminal
    write; ``None`` means every turn. Each admission, a re-admission included,
    captures the store's terminal bound, so the short bound is set before the
    delivery. Once the last fenced turn's terminal writer has started, that
    turn holds its bound and the store's ordinary bound is restored: a
    re-admitted turn that is not fenced closes its operation under the bound
    production uses, not one meant to expire.
    """

    BOUND_SECONDS = 0.1

    def __init__(self, store, *, fenced_turns=None):
        self.store = store
        self.release_tasks = []
        self.fenced_turns = fenced_turns
        self.ordinary_bound = store.terminal_timeout_seconds
        store.terminal_timeout_seconds = self.BOUND_SECONDS

    async def hold(self):
        backend = self.store.backend
        if backend.backend_type == "sqlite":
            import aiosqlite

            path = (await self.store.database.fetchone("PRAGMA database_list"))[2]
            connection = await aiosqlite.connect(path)
            await connection.execute("BEGIN IMMEDIATE")

            async def release():
                await connection.rollback()
                await connection.close()
        else:
            import asyncpg

            connection = await asyncpg.connect(backend._dsn)
            transaction = connection.transaction()
            await transaction.start()
            await connection.fetch("SELECT 1 FROM tool_effect_operations FOR UPDATE")

            async def release():
                await transaction.rollback()
                await connection.close()

        last_fenced = (self.fenced_turns is not None
                       and len(self.release_tasks) + 1 >= self.fenced_turns)

        async def release_after_terminal_deadline():
            try:
                while not backend._original_result_holds:
                    await asyncio.sleep(0.01)
                if last_fenced:
                    # No await between here and the restore: the retry's
                    # re-admission, a retry delay away, captures this bound.
                    self.store.terminal_timeout_seconds = self.ordinary_bound
                # The terminal writer started; let its bound expire while blocked.
                await asyncio.sleep(self.BOUND_SECONDS * 4)
            finally:
                await release()

        self.release_tasks.append(asyncio.create_task(release_after_terminal_deadline()))

    async def join(self):
        await asyncio.gather(*self.release_tasks)

    @staticmethod
    def terminal_bound(owner):
        """The bound the current turn's terminal journal write captured at admission."""
        return current_tool_effect_turn(owner).attempt._terminal._registration.timeout


async def fence_current_turn(owner, invocation_id):
    """Self-fence this turn exactly as the Distributed Stop owner does."""
    generation = owner._request_generation_for_current_task(invocation_id)
    assert owner.self_fence_current_request(invocation_id, generation=generation)
    await asyncio.Event().wait()


async def recipient(factory, *, consumer_id=SUBMITTED, source=a2a_task_submitted.SOURCE_NAME,
                    lease_seconds=None):
    case = await factory(tenant="tenant")
    agent, manager = case.agent, case.manager
    registry = SourceRegistry()
    registry.register(a2a_task_submitted.build_a2a_task_submitted_registration())
    registry.register(channels.build_channel_message_registration())
    logs = SignalLogStore(manager.task_store.backend)
    await logs.initialize()
    dispatcher = SignalDispatcher(agent=agent, registry=registry,
        lock_manager=OrderedLockManager(), store=logs)
    agent.dispatcher = dispatcher
    agent.signal_registry = registry
    await dispatcher.initialize_durable_delivery()
    options = {} if lease_seconds is None else {"lease_seconds": lease_seconds}
    selector = ({"correlation_selector": f"payload.{channels.DURABLE_COGNITION_MARKER}="
                 f"{channels.DURABLE_COGNITION_MARKER_VALUE}"} if source == channels.SOURCE_NAME else {})
    # Boot registers Core's A2A consumers with no attempt budget.
    await dispatcher.register_durable_consumer(DurableConsumerRegistration(
        consumer_id=consumer_id, source=source, agent_id=agent.did, max_attempts=0,
        **options, **selector))
    # The drainer is a resident runtime task; this component Agent never boots READY.
    agent._runtime_publication_ready.set()
    await dispatcher.start_durable_cognition_consumer(consumer_id)
    task = await manager.create_task(request(), creator_agent_id="did:kestrel:sender")
    if source == channels.SOURCE_NAME:
        signal = _channel_signal(agent.did, "fenced-channel-input")
    else:
        snapshot = await manager.get_task_snapshot(task.id, recipient_agent_id=manager.did)
        signal = build_signal_for_submitted_task(snapshot, agent.did)
    return SimpleNamespace(agent=agent, manager=manager, dispatcher=dispatcher, task=task,
        signal=signal, consumer_id=consumer_id,
        key=logical_operation_key(["signal-input-v1", submitted_input_identity(task.id, 0)]))


async def deliver(case, *, until=("acknowledged", "failed"), timeout=15):
    handle = await case.dispatcher.enqueue_durable_cognition(case.signal,
        source_event_id=case.signal.dedupe_key, consumer_id=case.consumer_id)
    return handle, await settled(case, until=until, timeout=timeout)


async def settled(case, *, until=("acknowledged", "failed"), timeout=15):
    async with asyncio.timeout(timeout):
        while True:
            deliveries = await case.dispatcher.list_durable_deliveries(consumer_id=case.consumer_id)
            if deliveries and deliveries[0].status in until:
                return deliveries[0]
            await asyncio.sleep(0.05)


async def journal_rows(case):
    db = case.agent.tool_effect_store.database
    return (await db.fetchall("SELECT state, latched FROM tool_effect_operations"),
            await db.fetchall("SELECT state FROM tool_effect_claims"))


async def close(case, *blocked):
    try:
        for write in blocked:
            await write.join()
    finally:
        await case.dispatcher.shutdown_durable_delivery()


async def test_fenced_claim_free_wake_reaches_cognition_again(native_feature_case_factory):
    """T1: no claim, fenced, re-claimed without a reboot or a second message."""
    case = await recipient(native_feature_case_factory)
    blocked = BlockedTerminalWrite(case.agent.tool_effect_store, fenced_turns=1)
    entered, bounds = [], []

    @governed
    async def cognition(owner, user_input, *, invocation_id=None, invocation_provenance=None, **kwargs):
        entered.append((invocation_provenance.operation_key, case.task.id in user_input,
                        invocation_provenance.readmission is not None))
        bounds.append(blocked.terminal_bound(owner))
        if len(entered) == 1:
            await blocked.hold()
            await fence_current_turn(owner, invocation_id)
        # A tool in the readmitted turn cannot spend the turn's authority again.
        with pytest.raises(ToolEffectReadmissionRefused) as refused:
            await owner.tool_effect_store.readmit_claim_free(
                namespace=["signal", invocation_provenance.source_locator],
                client_key=logical_operation_key(invocation_provenance.operation_key),
                request=dict(route=invocation_provenance.source_locator,
                             input_digest=invocation_provenance.input_digest),
                authority=invocation_provenance.readmission)
        assert refused.value.reason == "spent"
        return "handled the original input"

    case.agent.process_input = MethodType(cognition, case.agent)
    try:
        _handle, delivery = await deliver(case)
        assert entered == [(case.key, True, False), (case.key, True, True)], (
            "the second turn did not reach cognition with the same task and input revision")
        assert bounds == [blocked.BOUND_SECONDS, blocked.ordinary_bound]
        assert delivery.status == "acknowledged" and delivery.attempts == 2, delivery.last_error
        assert await journal_rows(case) == ([("CLOSED", 0)], [])
        # No new message: one durable event, and the sender's task never failed.
        backend = case.manager.task_store.backend
        assert (await backend.fetch_one("SELECT COUNT(*) FROM durable_signal_events"))[0] == 1
        snapshot = await case.manager.get_task_cancellation_snapshot(
            case.task.id, recipient_agent_id=case.manager.did)
        assert snapshot.state in {"submitted", "working"}
    finally:
        await close(case, blocked)


async def test_fenced_wake_with_only_not_executed_claims_reaches_cognition_again(
    native_feature_case_factory,
):
    """T2: a claim refused before dispatch is NOT_EXECUTED and does not fence the retry."""
    case = await recipient(native_feature_case_factory)
    blocked = BlockedTerminalWrite(case.agent.tool_effect_store, fenced_turns=1)
    entered, effects, bounds = [], [], []

    def refuse_before_dispatch():
        raise ResourceConflict("registration withdrawn before dispatch")

    async def effect():
        effects.append("ran")
        return "must not run"

    @governed
    async def cognition(owner, user_input, *, invocation_id=None, invocation_provenance=None, **kwargs):
        entered.append(invocation_provenance.operation_key)
        bounds.append(blocked.terminal_bound(owner))
        if len(entered) == 1:
            with pytest.raises(ResourceConflict):
                await execute_tool_effect(owner, registration="withdrawn-tool", arguments={},
                    execute=effect, validate_registration=refuse_before_dispatch)
            await blocked.hold()
            await fence_current_turn(owner, invocation_id)
        return "handled the original input"

    case.agent.process_input = MethodType(cognition, case.agent)
    try:
        _handle, delivery = await deliver(case)
        assert entered == [case.key, case.key], "the second turn did not reach cognition"
        assert bounds == [blocked.BOUND_SECONDS, blocked.ordinary_bound]
        assert delivery.status == "acknowledged" and delivery.attempts == 2, delivery.last_error
        assert effects == []
        assert await journal_rows(case) == ([("CLOSED", 0)], [("NOT_EXECUTED",)])
    finally:
        await close(case, blocked)


@pytest.mark.parametrize("before_fence", ["returned_ok", "returned_error", "closed"])
async def test_fenced_wake_after_effects_or_closure_is_refused(native_feature_case_factory, before_fence):
    """T3/C1: an executed effect, or a CLOSED operation, keeps reconcile-first.

    ``closed`` never blocks its terminal write, so it has no
    ``BlockedTerminalWrite``: its turn closes the operation under the store's
    ordinary bound, not one meant to expire (#4343).
    """
    case = await recipient(native_feature_case_factory)
    store = case.agent.tool_effect_store
    ordinary_bound = store.terminal_timeout_seconds
    blocked = None if before_fence == "closed" else BlockedTerminalWrite(store)
    entered, effects, bounds = [], [], []

    async def effect():
        effects.append("ran")
        return {"success": False} if before_fence == "returned_error" else "committed"

    @governed
    async def cognition(owner, user_input, *, invocation_id=None, invocation_provenance=None, **kwargs):
        entered.append(invocation_provenance.operation_key)
        bounds.append(BlockedTerminalWrite.terminal_bound(owner))
        if blocked is not None:
            await execute_tool_effect(owner, registration="owned-effect", arguments={}, execute=effect)
            await blocked.hold()
        await fence_current_turn(owner, invocation_id)

    case.agent.process_input = MethodType(cognition, case.agent)
    try:
        _handle, delivery = await deliver(case)
        # The fenced turn's write is under the short bound only where hold() blocks
        # it. Keyed on the case, not on the helper, so building the helper for
        # ``closed`` again (the #4343 flake) fails here every time.
        expected = ordinary_bound if before_fence == "closed" else BlockedTerminalWrite.BOUND_SECONDS
        assert bounds[:1] == [expected]
        assert delivery.status == "failed" and RECONCILE in delivery.last_error, delivery.last_error
        assert delivery.attempts == 2
        assert entered == [case.key], "a refused retry reached cognition"
        operations, claims = await journal_rows(case)
        if before_fence == "closed":
            assert (operations, claims, effects) == ([("CLOSED", 0)], [], [])
        else:
            assert operations == [("OPEN", 0)] and effects == ["ran"]
            assert claims == [("RETURNED_ERROR" if before_fence == "returned_error" else "RETURNED_OK",)]
    finally:
        await close(case, *([] if blocked is None else [blocked]))


async def test_channel_consumer_keeps_single_use_for_a_fenced_key(native_feature_case_factory):
    """T5/C4: a non-A2A consumer's fenced, OPEN, claim-free key stays refused.

    Forged consumer ids are refused where the rule is enforced, by the mint and
    by the store's durable lease check (tests/integration/
    test_tool_effect_readmission.py). A dispatcher-level forged consumer is not
    used here: PostgreSQL terminal custody refuses any consumer outside
    ``core_cognition_consumers()``, so its row could not be terminalized at all.
    """
    case = await recipient(native_feature_case_factory,
        consumer_id=channels.DURABLE_COGNITION_CONSUMER_ID, source=channels.SOURCE_NAME)
    blocked = BlockedTerminalWrite(case.agent.tool_effect_store)
    entered = []

    @governed
    async def cognition(owner, user_input, *, invocation_id=None, invocation_provenance=None, **kwargs):
        entered.append(invocation_provenance.readmission)
        await blocked.hold()
        await fence_current_turn(owner, invocation_id)

    case.agent.process_input = MethodType(cognition, case.agent)
    try:
        _handle, delivery = await deliver(case)
        assert delivery.status == "failed" and RECONCILE in delivery.last_error, delivery.last_error
        assert delivery.attempts == 2
        assert entered == [None], "a non-A2A consumer was given readmission authority"
        assert await journal_rows(case) == ([("OPEN", 0)], [])
        # The endpoint provenance factory cannot carry an authority either.
        with pytest.raises(TypeError):
            request_provenance(source_kind="signal", source_locator=case.signal.source,
                operation_key="forged", readmission=object())
    finally:
        await close(case, blocked)


def lose_first_lease(dispatcher, entered):
    """The first turn's renewal write is lost, as in #4081: its lease is gone."""
    original_renew = dispatcher.renew_durable_delivery_lease
    refused = []

    async def renew(**kwargs):
        if len(entered) == 1:
            refused.append(kwargs["delivery_id"])
            return None
        return await original_renew(**kwargs)

    dispatcher.renew_durable_delivery_lease = renew
    return refused


async def outlive_cancellation(allow_exit):
    while not allow_exit.is_set():
        with suppress(asyncio.CancelledError):
            await allow_exit.wait()


async def operation_attempts(case):
    return await case.agent.tool_effect_store.database.fetchall(
        "SELECT attempt_id, state FROM tool_effect_operations")


@pytest.mark.parametrize("first_turn", ["ungoverned", "closed"])
async def test_kept_alive_route_settling_after_both_scans_is_drained(native_feature_case_factory,
                                                                     first_turn):
    """T6: the retained route's release arms the drain; no new signal arrives.

    ``closed``: the first turn is governed, and its journal operation is
    CLOSED when the route that outlived cancellation finally ends. The drained
    retry is refused before cognition, as every CLOSED operation is (C1).
    """
    case = await recipient(native_feature_case_factory, lease_seconds=1)
    dispatcher = case.dispatcher
    calls, allow_exit = [], asyncio.Event()
    refused_renewals = lose_first_lease(dispatcher, calls)

    async def ungoverned(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            await outlive_cancellation(allow_exit)
            return "settled after its dispatch gave up"
        return "drained retry"

    @governed
    async def governed_turn(owner, user_input, *, invocation_id=None, invocation_provenance=None, **kwargs):
        calls.append(user_input)
        await outlive_cancellation(allow_exit)
        return "settled after its dispatch gave up"

    case.agent.process_input = (ungoverned if first_turn == "ungoverned"
                                else MethodType(governed_turn, case.agent))
    try:
        handle = await dispatcher.enqueue_durable_cognition(case.signal,
            source_event_id=case.signal.dedupe_key, consumer_id=case.consumer_id)
        async with asyncio.timeout(10):
            result = await handle.wait()
        assert refused_renewals and "still draining" in (result.error or ""), result
        assert dispatcher._retained_durable_cognition_tasks, "the route was not kept alive"
        # Both scans have looked and found the row leased: nothing is armed.
        async with asyncio.timeout(10):
            while (dispatcher._durable_cognition_drainers.get(case.consumer_id) is not None
                   or dispatcher._durable_cognition_drain_timers.get(case.consumer_id) is not None):
                await asyncio.sleep(0.05)
        [row] = await dispatcher.list_durable_deliveries(consumer_id=case.consumer_id)
        assert row.status == "leased" and row.attempts == 1
        allow_exit.set()
        if first_turn == "ungoverned":
            delivery = await settled(case, until=("acknowledged",), timeout=10)
            assert delivery.attempts == 2 and len(calls) == 2
        else:
            delivery = await settled(case, until=("failed",), timeout=10)
            assert RECONCILE in delivery.last_error and delivery.attempts == 2, delivery.last_error
            assert len(calls) == 1, "a retry of a CLOSED operation re-entered cognition"
            assert [state for _attempt, state in await operation_attempts(case)] == ["CLOSED"]
        backend = case.manager.task_store.backend
        assert (await backend.fetch_one("SELECT COUNT(*) FROM durable_signal_events"))[0] == 1
    finally:
        allow_exit.set()
        await close(case)


async def test_lease_recovered_while_its_route_still_runs_mints_no_authority(
    native_feature_case_factory, caplog,
):
    """A lease taken back from a stale owner does not prove its route settled.

    The first turn ignores its cancellation and is retained, still holding its
    journal attempt. While its host sleeps, a sibling recovers that lease as a
    stale owner's, and this dispatcher claims the delivery again. No authority
    is minted: the live attempt is not superseded, and the second turn is
    refused before cognition instead of running alongside the first.
    """
    case = await recipient(native_feature_case_factory, lease_seconds=1)
    dispatcher = case.dispatcher
    entered, live_attempt, allow_exit = [], [], asyncio.Event()
    lose_first_lease(dispatcher, entered)
    caplog.set_level("WARNING", logger="kestrel_sovereign.signals.dispatcher")

    @governed
    async def cognition(owner, user_input, *, invocation_id=None, invocation_provenance=None, **kwargs):
        entered.append(invocation_provenance.readmission)
        live_attempt.append(current_tool_effect_turn(owner).attempt.attempt_id)
        if len(entered) == 1:
            await outlive_cancellation(allow_exit)
        return "handled the original input"

    case.agent.process_input = MethodType(cognition, case.agent)
    try:
        handle = await dispatcher.enqueue_durable_cognition(case.signal,
            source_event_id=case.signal.dedupe_key, consumer_id=case.consumer_id)
        async with asyncio.timeout(10):
            result = await handle.wait()
        assert "still draining" in (result.error or ""), result
        [route] = dispatcher._retained_durable_cognition_tasks
        recovered = await dispatcher.durable_store.recover_abandoned_leases(
            agent_id=case.agent.did, recovering_owner_id="dispatcher:sibling-host",
            stale_before=datetime.now(timezone.utc) + timedelta(hours=1))
        assert recovered == 1
        dispatcher._schedule_durable_cognition_drain(case.consumer_id, delay=0)
        delivery = await settled(case, timeout=10)
        assert entered == [None], "a second turn ran alongside the live route"
        assert delivery.status == "failed", delivery
        assert RECONCILE in delivery.last_error and delivery.attempts == 2, delivery.last_error
        assert "No tool-effect re-admission" in caplog.text
        assert await operation_attempts(case) == [(live_attempt[0], "OPEN")]
        assert not route.done()
        allow_exit.set()
        await asyncio.wait({route}, timeout=10)
        # Never superseded: the live attempt closes its operation as itself.
        assert await operation_attempts(case) == [(live_attempt[0], "CLOSED")]
    finally:
        allow_exit.set()
        await close(case)


async def test_an_unfinished_route_for_the_delivery_or_its_key_contends(native_feature_case_factory):
    """Either the same delivery or the same journal key may hold the attempt.

    Two deliveries can share one journal key: a WORKING wake refers to the
    same admitted input as its SUBMITTED wake.
    """
    case = await recipient(native_feature_case_factory)
    dispatcher = case.dispatcher
    release = asyncio.Event()

    async def route(delivery_id, key):
        contended = dispatcher._enter_durable_cognition_route(
            SimpleNamespace(delivery_id=delivery_id, attempts=2, consumer_id=SUBMITTED), key)
        await release.wait()
        return contended

    try:
        held = asyncio.create_task(route("delivery-1", "key-1"))
        await asyncio.sleep(0)
        probes = {name: asyncio.create_task(route(*inputs)) for name, inputs in {
            "same delivery": ("delivery-1", "key-2"), "same key": ("delivery-2", "key-1"),
            "neither": ("delivery-3", "key-3")}.items()}
        await asyncio.sleep(0)
        release.set()
        assert {name: await task for name, task in probes.items()} == {
            "same delivery": True, "same key": True, "neither": False}
        assert await held is False
        await asyncio.sleep(0)
        assert dispatcher._durable_cognition_route_inputs == {}, "a finished route still contends"
        release.clear()
        again = asyncio.create_task(route("delivery-1", "key-1"))
        await asyncio.sleep(0)
        release.set()
        assert await again is False
    finally:
        release.set()
        await close(case)


async def test_wake_fenced_on_every_attempt_stops_at_the_readmission_cap(
    native_feature_case_factory, caplog,
):
    """C3: max_attempts=0 with a 1 s retry would re-admit forever without the cap."""
    case = await recipient(native_feature_case_factory)
    store = case.agent.tool_effect_store
    store.max_claim_free_readmissions = 2
    blocked = BlockedTerminalWrite(store)
    entered = []
    caplog.set_level("WARNING", logger="kestrel_sovereign.tool_effect_store")

    @governed
    async def cognition(owner, user_input, *, invocation_id=None, invocation_provenance=None, **kwargs):
        entered.append(invocation_provenance.operation_key)
        await blocked.hold()
        await fence_current_turn(owner, invocation_id)

    case.agent.process_input = MethodType(cognition, case.agent)
    try:
        _handle, delivery = await deliver(case, timeout=30)
        assert delivery.status == "failed" and RECONCILE in delivery.last_error, delivery.last_error
        # One original attempt, two re-admissions, then the cap refuses.
        assert entered == [case.key] * 3
        assert delivery.attempts == 4
        assert caplog.text.count("Re-admitted claim-free tool-effect operation") == 2
        assert "re-admission cap reached" in caplog.text
        assert await journal_rows(case) == ([("OPEN", 0)], [])
    finally:
        await close(case, blocked)


async def test_authority_not_needed_by_its_turn_is_spent_by_that_admission(native_feature_case_factory):
    """C4: a nested admission inheriting the provenance cannot supersede the turn."""
    from kestrel_sovereign.signals.durable import DurableSignalStore
    from kestrel_sovereign.tool_effect_store import claim_free_readmission
    from kestrel_sovereign.tools.effect_journal import admit_tool_effect_turn

    case = await native_feature_case_factory(tenant="tenant")
    agent = case.agent
    deliveries = DurableSignalStore(agent.tool_effect_store.backend)
    await deliveries.initialize()
    owner_id = "dispatcher:spend-on-admission"
    await deliveries.register_runtime_owner(agent_id=agent.did, owner_id=owner_id)
    await deliveries.register_consumer(DurableConsumerRegistration(consumer_id=SUBMITTED,
        source=a2a_task_submitted.SOURCE_NAME, agent_id=agent.did, max_attempts=0))
    task = await case.manager.create_task(request(), creator_agent_id="did:kestrel:sender")
    snapshot = await case.manager.get_task_snapshot(task.id, recipient_agent_id=case.manager.did)
    signal = build_signal_for_submitted_task(snapshot, agent.did)
    persisted = await deliveries.persist_signal(signal, agent_id=agent.did,
        source_event_id=signal.dedupe_key, retention_days=1)
    lease = await deliveries.claim_delivery_for_event(agent_id=agent.did, consumer_id=SUBMITTED,
        event_id=persisted.event_id, executor_id=owner_id)
    # The first attempt ended before its turn admitted anything.
    await deliveries.nack_delivery(agent_id=agent.did, consumer_id=SUBMITTED,
        delivery_id=lease.delivery_id, lease_token=lease.lease_token, error="refused before admission")
    lease = await deliveries.claim_delivery_for_event(agent_id=agent.did, consumer_id=SUBMITTED,
        event_id=persisted.event_id, executor_id=owner_id)
    granted = claim_free_readmission(lease, client_key=logical_operation_key("fresh-input"))
    admission = dict(namespace=["signal", signal.source], client_key="fresh-input",
        request={"route": signal.source, "input_digest": "fresh"}, readmission=granted)
    turn = await admit_tool_effect_turn(agent, invocation_id="first-admission", **admission)
    try:
        assert granted.spend() is True, "an authority admit did not need outlived the admission"
        with pytest.raises(ToolEffectReadmissionRefused) as refused:
            await admit_tool_effect_turn(agent, invocation_id="nested-admission", **admission)
        assert refused.value.reason == "spent"
    finally:
        await turn.close()
    rows = await agent.tool_effect_store.database.fetchall(
        "SELECT attempt_id, state FROM tool_effect_operations")
    assert rows == [(turn.attempt.attempt_id, "CLOSED")]
