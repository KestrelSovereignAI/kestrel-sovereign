"""Drive an isolated email producer through Core with a temporary durable ledger."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace

import pytest
from kestrel_sdk.isolated_feature import HostIngressCapabilities

from kestrel_sovereign.features.channels.feature import ChannelFeature
from kestrel_sovereign.features.isolated_runtime import ProxyFeature
from kestrel_sovereign.privacy import get_privacy_preset
from kestrel_sovereign.storage.async_database import AsyncDatabase
from tests.unit.test_durable_signal_delivery import _channel_dispatcher, _close
from tests.unit.test_isolated_feature_runtime import (
    FakeIsolatedClient,
    _FakeStorage,
    _TEST_AGENT_DID,
    _cfg_runtime,
)


class CursorEmailClient(FakeIsolatedClient):
    """A synthetic producer whose notification write does not commit its cursor."""

    ack_handler = "email-inbound-ack"

    def __init__(self, *, registration, **kwargs):
        super().__init__(**kwargs)
        self.registration = registration
        self.host_ingress_capabilities = HostIngressCapabilities(names=(self.ack_handler,))
        self.pending = set()
        self.checkpointed = []
        self.ack_attempts = []
        self.lost_ack = False
        self.delayed_ack = None
        self.ack_started = asyncio.Event()
        self.finish_ack = asyncio.Event()
        self.restart_notice = None
        self.retiring_notice = None
        self.replacement_sent = asyncio.Event()
        self.finish_start = asyncio.Event()
        self.starts = 0

    @property
    def capabilities(self):
        return {"channel": {"channel_type": "email", **self.registration}}

    async def health(self):
        return self.restart_notice is None or self.starts > 1

    async def stop(self):
        if self.retiring_notice is not None:
            key, self.retiring_notice = self.retiring_notice, None
            await self.emit(key)
        await super().stop()

    async def start(self):
        await super().start()
        self.starts += 1
        if self.starts > 1 and self.restart_notice is not None:
            await self.emit(self.restart_notice)
            self.replacement_sent.set()
            await self.finish_start.wait()

    async def emit(self, key, *, handler=None, ack_key=None):
        self.pending.add(key)
        handler = self.event_handler if handler is None else handler
        await handler({
            "type": "channel.inbound",
            "payload": {
                "message": {
                    "id": key,
                    "channel_type": "email",
                    "direction": "inbound",
                    "sender": "sender@example.test",
                    "recipient": "mailbox@example.test",
                    "content": "Synthetic inbox notice",
                    "metadata": {"dedupe_key": key},
                },
                "_host_ingress_ack": {
                    "name": self.ack_handler,
                    "payload": {"dedupe_key": key if ack_key is None else ack_key},
                },
            },
        })

    async def call_host_ingress(self, name, payload):
        assert name == self.ack_handler
        key = payload["dedupe_key"]
        self.ack_attempts.append((self.starts, key))
        if self.starts == 1 and key == self.delayed_ack:
            self.ack_started.set()
            await self.finish_ack.wait()
            raise ConnectionError("old child exited before receiving its ACK")
        if self.lost_ack:
            raise ConnectionError("synthetic lost ACK")
        if key in self.pending:
            self.pending.remove(key)
            self.checkpointed.append(key)
        return {"status": "ok", "http_status": 200, "state": "acknowledged"}


@pytest.fixture
def cursor_email_channel(monkeypatch, tmp_path):
    monkeypatch.setenv("KESTREL_FEATURE_TESTFEATURE_BIN", "/bin/test-service")

    @asynccontextmanager
    async def start(*, privacy=None, **registration):
        path = tmp_path / "synthetic-email.db"
        backend, agent, dispatcher = await _channel_dispatcher(path, _TEST_AGENT_DID)
        agent.storage = _FakeStorage()
        agent.storage.db = AsyncDatabase(backend)
        agent.storage_path = str(path)
        agent.signal_registry = dispatcher._registry
        agent.dispatcher = dispatcher
        agent.features = {}
        if privacy is not None:
            agent.privacy_config = get_privacy_preset(privacy)
        channel = ChannelFeature(agent)
        agent.features["ChannelFeature"] = channel

        def make_client(**kwargs):
            return CursorEmailClient(registration=registration, **kwargs)

        proxy = ProxyFeature(
            agent,
            replace(_cfg_runtime(), distribution="kestrel-channel-email"),
            client_factory=make_client,
        )
        async with AsyncExitStack() as cleanup:
            cleanup.push_async_callback(_close, backend, agent)
            cleanup.push_async_callback(dispatcher.shutdown_durable_delivery)
            cleanup.push_async_callback(channel.shutdown)
            cleanup.push_async_callback(proxy.shutdown)
            await channel.initialize()
            await proxy.initialize()
            yield proxy, backend, dispatcher

    return start


async def _settle_email_ingress(proxy):
    # Once routing settles (including any gate wait), it has scheduled any ACK.
    await asyncio.wait_for(asyncio.gather(*proxy._event_ingress_tasks), timeout=5)
    await asyncio.wait_for(asyncio.gather(*proxy._deferred_acknowledged_event_tasks), timeout=5)
    # Exhausting the ACK retries retires the source and may cancel its ACK task.
    await asyncio.wait_for(asyncio.gather(*proxy._event_ack_tasks, return_exceptions=True), timeout=5)


async def test_email_negotiates_ack_after_supervised_restart(cursor_email_channel, monkeypatch):
    key = "email:mailbox:after-restart"
    async with cursor_email_channel(receive_only=True) as (proxy, backend, dispatcher):
        client = proxy._client
        assert client.kwargs["config"]["_kestrel_host_runtime_capabilities"] == [
            "channel-inbound-acknowledgement-v1"
        ]
        admit = dispatcher.enqueue_durable_cognition
        reached_admission = asyncio.Event()
        finish_admission = asyncio.Event()

        async def admit_when_released(*args, **kwargs):
            reached_admission.set()
            await finish_admission.wait()
            return await admit(*args, **kwargs)

        monkeypatch.setattr(dispatcher, "enqueue_durable_cognition", admit_when_released)
        advertised = client.host_ingress_capabilities
        client.host_ingress_capabilities = None
        client.restart_notice = key
        await asyncio.wait_for(client.replacement_sent.wait(), timeout=5)
        assert proxy._traffic_gate.closed
        assert client.pending == {key}
        assert not client.checkpointed
        assert await dispatcher.list_durable_deliveries() == []
        client.host_ingress_capabilities = advertised
        client.finish_start.set()
        try:
            await asyncio.wait_for(reached_admission.wait(), timeout=5)
            assert not proxy._traffic_gate.closed
            assert not client.ack_attempts
            assert client.pending == {key}
        finally:
            finish_admission.set()
        await _settle_email_ingress(proxy)
        assert client.checkpointed == [key]
        assert client.pending == set()
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.event.source_event_id == key
        assert await backend.fetch_val("SELECT id FROM channel_messages") == key


async def test_email_retiring_incarnation_cannot_ack_after_in_place_restart(cursor_email_channel):
    old_key = "email:mailbox:old-process"
    new_key = "email:mailbox:new-process"
    async with cursor_email_channel(receive_only=True) as (proxy, _, dispatcher):
        client = proxy._client
        client.retiring_notice = old_key
        client.restart_notice = new_key
        await asyncio.wait_for(client.replacement_sent.wait(), timeout=5)
        assert client.pending == {old_key, new_key}
        client.finish_start.set()
        await _settle_email_ingress(proxy)
        assert client.checkpointed == [new_key]
        assert client.pending == {old_key}
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.event.source_event_id == new_key


async def test_email_ack_retry_cannot_cross_supervised_incarnations(cursor_email_channel, monkeypatch):
    monkeypatch.setattr(
        "kestrel_sovereign.features.isolated_runtime._EVENT_INGRESS_ACK_TIMEOUT", 10
    )
    old_key = "email:mailbox:admitted-before-restart"
    new_key = "email:mailbox:admitted-after-restart"
    async with cursor_email_channel(receive_only=True) as (proxy, _, dispatcher):
        client = proxy._client
        client.delayed_ack = old_key
        await client.emit(old_key)
        try:
            await asyncio.wait_for(client.ack_started.wait(), timeout=5)
            client.restart_notice = new_key
            await asyncio.wait_for(client.replacement_sent.wait(), timeout=5)
        finally:
            client.finish_ack.set()
            client.finish_start.set()
        await _settle_email_ingress(proxy)
        assert client.ack_attempts == [(1, old_key), (2, new_key)]
        assert client.checkpointed == [new_key]
        assert client.pending == {old_key}
        assert len(await dispatcher.list_durable_deliveries()) == 2


@pytest.mark.parametrize("refusal", ["storage", "unadvertised", "mismatched-key", "disabled"])
async def test_email_refused_admission_leaves_checkpoint_pending(cursor_email_channel, refusal):
    key = "email:mailbox:refused"
    async with cursor_email_channel(receive_only=True) as (proxy, backend, dispatcher):
        client = proxy._client
        if refusal == "storage":
            await backend.execute(
                "CREATE TRIGGER refuse_notice BEFORE INSERT ON durable_signal_events "
                "BEGIN SELECT RAISE(ABORT, 'synthetic admission failure'); END"
            )
        elif refusal == "unadvertised":
            client.host_ingress_capabilities = None
        elif refusal == "disabled":
            proxy._channel_adapter.config.enabled = False
        await client.emit(key, ack_key="unexpected-key" if refusal == "mismatched-key" else key)
        await _settle_email_ingress(proxy)
        assert client.pending == {key}
        assert not client.checkpointed
        assert await dispatcher.list_durable_deliveries() == []
        if refusal == "storage":
            await backend.execute("DROP TRIGGER refuse_notice")
            await client.emit(key)
            await _settle_email_ingress(proxy)
            assert client.checkpointed == [key]
        else:
            assert await backend.fetch_val("SELECT COUNT(*) FROM channel_messages") == 0


@pytest.mark.parametrize(
    "registration", [{"receive_only": True}, {"send_tool": "email_send"}],
    ids=["receive-only", "send-enabled"],
)
async def test_email_replay_after_lost_ack_reuses_admission(cursor_email_channel, registration):
    key = "email:mailbox:lost-ack"
    async with cursor_email_channel(**registration) as (proxy, backend, dispatcher):
        first = proxy._client
        first.lost_ack = True
        await first.emit(key)
        await _settle_email_ingress(proxy)
        assert first.pending == {key}
        assert first.ack_attempts
        [original] = await dispatcher.list_durable_deliveries()

        await proxy.shutdown()
        await proxy.initialize()
        replacement = proxy._client
        assert replacement is not first
        assert proxy._live_channel_capability().send_tool == registration.get("send_tool")
        # A previous client can still hold a callback reference in the host.
        await first.emit("email:mailbox:late-old-client")
        await first.emit("email:mailbox:late-constructor-callback", handler=first.kwargs["event_handler"])
        await replacement.emit(key)
        await _settle_email_ingress(proxy)

        assert not first.checkpointed
        assert replacement.checkpointed == [key]
        [replayed] = await dispatcher.list_durable_deliveries()
        assert replayed.event.event_id == original.event.event_id
        assert await backend.fetch_val("SELECT COUNT(*) FROM channel_messages") == 1


async def test_ephemeral_email_waits_for_terminal_delivery_and_hides_history(cursor_email_channel):
    key = "email:mailbox:ephemeral"
    async with cursor_email_channel(privacy="ephemeral", receive_only=True) as (proxy, backend, dispatcher):
        started = asyncio.Event()
        finish = asyncio.Event()

        async def process_notice(_prompt):
            started.set()
            await finish.wait()

        proxy.agent.process_input = process_notice
        client = proxy._client
        try:
            await client.emit(key)
            await asyncio.wait_for(started.wait(), timeout=5)
            assert client.pending == {key}
            assert not client.checkpointed
            [delivery] = await dispatcher.list_durable_deliveries()
            assert delivery.event.payload == {"_privacy_gated": "none"}
            assert await backend.fetch_val("SELECT COUNT(*) FROM channel_messages") == 0
        finally:
            finish.set()
        await _settle_email_ingress(proxy)
        assert client.checkpointed == [key]
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.status == "acknowledged"
