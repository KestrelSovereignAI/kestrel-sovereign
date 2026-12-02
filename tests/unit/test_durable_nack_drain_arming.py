"""A RETRY NACK arms the drain for every started cognition consumer (#4279).

``nack_durable_delivery`` used to arm the dispatcher-owned drain only for the
channel consumer. A NACK of an A2A delivery left its ``RETRY`` row with
nothing to claim it again unless some other path happened to re-arm the
consumer. The rule is now one for every consumer this dispatcher started.

A real dispatcher over a real ledger, on SQLite and PostgreSQL.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from kestrel_sovereign.signals import (
    RETRY,
    DurableConsumerRegistration,
    OrderedLockManager,
    Signal,
    SignalDispatcher,
    SignalLogStore,
    SignalMode,
    SourceRegistry,
)
from kestrel_sovereign.signals.sources import (
    a2a,
    a2a_question_answered,
    a2a_task_submitted,
    channels,
    core_cognition_consumers,
)
from tests.unit.test_durable_signal_delivery import _Agent, _close

pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(60)]

RETRY_DELAY = timedelta(hours=1)


async def _dispatcher(backend_factory, did: str):
    backend = backend_factory()
    await backend.connect()
    logs = SignalLogStore(backend)
    await logs.initialize()
    agent = _Agent(did)
    registry = SourceRegistry()
    registry.register(channels.build_channel_message_registration())
    registry.register(a2a.build_a2a_task_complete_registration())
    registry.register(a2a_question_answered.build_a2a_question_answered_registration())
    registry.register(a2a_task_submitted.build_a2a_task_submitted_registration())
    dispatcher = SignalDispatcher(
        agent=agent, registry=registry, lock_manager=OrderedLockManager(), store=logs,
    )
    await dispatcher.initialize_durable_delivery()
    return backend, agent, dispatcher


async def _drainer_idle(dispatcher, consumer_id: str) -> None:
    async with asyncio.timeout(10):
        while (drainer := dispatcher._durable_cognition_drainers.get(consumer_id)) is not None:
            await asyncio.wait({drainer})
            await asyncio.sleep(0)


async def _claimed_delivery(dispatcher, agent, consumer_id: str, source: str):
    await dispatcher.register_durable_consumer(DurableConsumerRegistration(
        consumer_id=consumer_id, source=source, agent_id=agent.did, max_attempts=0,
    ))
    signal = Signal(
        source=source, kind="inbound", mode=SignalMode.COGNITION,
        payload={"content": f"wake for {consumer_id}"}, target_agent=agent.did,
    )
    await dispatcher.durable_store.persist_signal(
        signal, agent_id=agent.did, source_event_id=f"event:{consumer_id}",
        retention_days=1,
        caller_identity_factory=lambda: dispatcher._protect_durable_caller_identity(signal),
    )
    delivery = await dispatcher.claim_durable_delivery_for_event(
        consumer_id=consumer_id, event_id=signal.id,
        executor_id=dispatcher._durable_delivery_owner,
    )
    assert delivery is not None and delivery.lease_token
    return delivery


async def _retry_nack(dispatcher, consumer_id: str, delivery):
    retried = await dispatcher.nack_durable_delivery(
        consumer_id=consumer_id, delivery_id=delivery.delivery_id,
        lease_token=delivery.lease_token, error="self-fenced turn", retry_delay=RETRY_DELAY,
    )
    assert retried is not None and retried.status == RETRY
    return retried


@pytest.mark.parametrize(
    ("consumer_id", "source"), core_cognition_consumers(),
    ids=[consumer_id for consumer_id, _source in core_cognition_consumers()],
)
async def test_retry_nack_arms_the_drain_for_every_started_consumer(
    native_a2a_backend_factory, consumer_id, source,
):
    backend, agent, dispatcher = await _dispatcher(
        native_a2a_backend_factory, "did:agent:nack-arms-drain")
    try:
        await dispatcher.start_durable_cognition_consumer(consumer_id)
        # The start scan finds an empty ledger and arms nothing.
        await _drainer_idle(dispatcher, consumer_id)
        delivery = await _claimed_delivery(dispatcher, agent, consumer_id, source)
        assert consumer_id not in dispatcher._durable_cognition_drain_timers

        await _retry_nack(dispatcher, consumer_id, delivery)

        timer = dispatcher._durable_cognition_drain_timers.get(consumer_id)
        assert timer is not None, f"a RETRY NACK for {consumer_id} armed no drain"
        # Armed from the row's own deadline, not as an immediate rescan.
        remaining = timer.when() - asyncio.get_running_loop().time()
        assert RETRY_DELAY.total_seconds() / 2 < remaining <= RETRY_DELAY.total_seconds() + 60
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)


async def test_retry_nack_arms_nothing_for_a_consumer_this_dispatcher_did_not_start(
    native_a2a_backend_factory,
):
    consumer_id = a2a_task_submitted.DURABLE_COGNITION_CONSUMER_ID
    backend, agent, dispatcher = await _dispatcher(
        native_a2a_backend_factory, "did:agent:nack-unstarted")
    try:
        delivery = await _claimed_delivery(
            dispatcher, agent, consumer_id, a2a_task_submitted.SOURCE_NAME)

        await _retry_nack(dispatcher, consumer_id, delivery)

        assert consumer_id not in dispatcher._started_durable_cognition_consumers
        assert consumer_id not in dispatcher._durable_cognition_drain_timers
        assert consumer_id not in dispatcher._durable_cognition_drainers
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)
