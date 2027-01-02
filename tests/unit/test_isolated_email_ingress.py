"""Drive an isolated email producer through Core with a temporary durable ledger."""

import asyncio
import importlib
import os
import shutil
import sys
import venv
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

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
                "message": self.message(key),
                "_host_ingress_ack": {
                    "name": self.ack_handler,
                    "payload": {"dedupe_key": key if ack_key is None else ack_key},
                },
            },
        })

    @staticmethod
    def message(key):
        return {
            "id": key, "channel_type": "email", "direction": "inbound",
            "sender": "sender@example.test", "recipient": "mailbox@example.test",
            "content": "Synthetic inbox notice", "metadata": {"dedupe_key": key},
        }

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


class LegacyEmailClient(CursorEmailClient):
    async def start(self):
        if self.kwargs["config"].keys() - {"enabled", "disabled_skills"}:
            raise ValueError("unknown email config key")
        self.host_ingress_capabilities = None
        await super().start()


@pytest.fixture
def cursor_email_channel(monkeypatch, tmp_path):
    child_env = tmp_path / "child-venv"
    venv.create(child_env, with_pip=False, symlinks=os.name != "nt")
    site_packages = next(child_env.glob("lib/python*/site-packages"), child_env / "Lib/site-packages")

    @asynccontextmanager
    async def start(
        *, privacy=None, declares_ack=True, client_type=CursorEmailClient,
        cached_distribution=None, bin_override=False, **registration
    ):
        if cached_distribution is not None:
            shutil.copytree(cached_distribution, site_packages / cached_distribution.name)
        else:
            metadata = site_packages / "kestrel_channel_email-1.0.dist-info"
            metadata.mkdir()
            (metadata / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: kestrel-channel-email\nVersion: 1.0\n"
            )
            if declares_ack:
                (metadata / "entry_points.txt").write_text(
                    "[kestrel.host_runtime_capabilities]\n"
                    "channel-inbound-acknowledgement-v1 = kestrel_channel_email.service:main\n"
                )
        if bin_override:
            monkeypatch.setenv("KESTREL_FEATURE_TESTFEATURE_BIN", "/bin/test-service")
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
            return client_type(registration=registration, **kwargs)

        proxy = ProxyFeature(
            agent,
            replace(
                _cfg_runtime(), distribution="kestrel-channel-email",
                service="kestrel_channel_email.service:main", venv=str(child_env),
            ),
            client_factory=make_client,
        )
        # The facade is synthetic. Leave this prebuilt metadata-only venv as
        # supplied, and exercise Core's real metadata probe at launch.
        monkeypatch.setattr(proxy, "_ensure_venv_without_blocking_event_loop", AsyncMock())
        config = {"enabled": True, "disabled_skills": []}
        if not declares_ack and cached_distribution is None:
            config["_kestrel_host_runtime_capabilities"] = ["channel-inbound-acknowledgement-v1"]
        monkeypatch.setattr(proxy, "_load_host_config", AsyncMock(return_value=config))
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


@pytest.mark.parametrize("bin_override", [False, True], ids=["undeclared", "unverified-bin"])
async def test_email_without_verified_ack_declaration_starts_and_routes_legacy(
    cursor_email_channel, caplog, bin_override
):
    async with cursor_email_channel(
        receive_only=True, declares_ack=bin_override, client_type=LegacyEmailClient,
        bin_override=bin_override,
    ) as (proxy, backend, dispatcher):
        client = proxy._client
        assert client.started
        assert client.kwargs["config"] == {"enabled": True, "disabled_skills": []}
        assert "using legacy inbound routing" in caplog.text
        await client.event_handler({
            "type": "channel.inbound",
            "payload": {
                "id": "email:legacy", "direction": "inbound", "channel_type": "email",
                "sender": "sender@example.test", "recipient": "mailbox@example.test",
                "content": "Legacy notice",
            },
        })
        await _settle_email_ingress(proxy)
        assert await backend.fetch_val("SELECT id FROM channel_messages") == "email:legacy"
        assert await dispatcher.list_durable_deliveries() == []
        assert client.ack_attempts == []


async def test_cached_email_011_accepts_core_config_without_ack_marker(
    cursor_email_channel, monkeypatch
):
    cached = os.environ.get("KESTREL_TEST_EMAIL_011_WHEEL_TREE")
    if not cached:
        pytest.skip("Set KESTREL_TEST_EMAIL_011_WHEEL_TREE to the extracted 0.1.1 wheel")
    wheel = Path(cached)
    monkeypatch.syspath_prepend(str(wheel))
    service_module = importlib.import_module("kestrel_channel_email.service")
    assert Path(sys.modules[service_module.__name__].__file__).is_relative_to(wheel)

    class ValidatingClient(LegacyEmailClient):
        async def start(self):
            # The released service override of on_initialize would start its
            # mailbox worker. Exercise only its actual config validator.
            await service_module.EmailService().configure(self.kwargs["config"])
            await super().start()

    async with cursor_email_channel(
        receive_only=True, client_type=ValidatingClient,
        cached_distribution=wheel / "kestrel_channel_email-0.1.1.dist-info",
    ) as (proxy, _, _):
        config = proxy._client.kwargs["config"]
        assert config == {"enabled": True, "disabled_skills": []}
        with pytest.raises(service_module.ReviewError, match="mailbox binding"):
            await service_module.EmailService().configure({
                **config, "_kestrel_host_runtime_capabilities": [
                    "channel-inbound-acknowledgement-v1"
                ],
            })


async def test_email_declared_ack_capability_offers_marker_and_receipt(cursor_email_channel):
    key = "email:mailbox:declared"
    async with cursor_email_channel(receive_only=True) as (proxy, _, dispatcher):
        client = proxy._client
        assert client.kwargs["config"]["_kestrel_host_runtime_capabilities"] == [
            "channel-inbound-acknowledgement-v1"
        ]
        await client.emit(key)
        await _settle_email_ingress(proxy)
        assert client.checkpointed == [key]
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.event.payload["message_id"] == key
        assert delivery.event.source_event_id != key


async def test_email_reload_releases_retired_deferred_slot(cursor_email_channel, monkeypatch):
    old_key = "email:mailbox:old-deferred"
    new_key = "email:mailbox:new-deferred"
    async with cursor_email_channel(receive_only=True) as (proxy, backend, dispatcher):
        previous = proxy._client
        close_gate = proxy._close_traffic_gate
        register_handler = proxy._register_event_handler

        async def notice_from_old_child():
            await close_gate()
            await previous.emit(old_key)
            await asyncio.gather(*proxy._event_ingress_tasks)
            assert len(proxy._deferred_acknowledged_event_tasks) == 1

        async def notice_from_replacement(child):
            await register_handler(child)
            assert proxy._traffic_gate.closed
            await child.emit(new_key)
            await asyncio.gather(*proxy._event_ingress_tasks)
            assert child.pending == {new_key}
            assert await dispatcher.list_durable_deliveries() == []

        monkeypatch.setattr(proxy, "_close_traffic_gate", notice_from_old_child)
        monkeypatch.setattr(proxy, "_register_event_handler", notice_from_replacement)
        await proxy.reload()
        await _settle_email_ingress(proxy)

        replacement = proxy._client
        assert replacement is not previous
        assert replacement.checkpointed == [new_key]
        assert replacement.ack_attempts == [(1, new_key)]
        assert previous.pending == {old_key}
        assert previous.ack_attempts == []
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.event.payload["message_id"] == new_key
        assert await backend.fetch_val("SELECT id FROM channel_messages") == delivery.event.source_event_id

        await replacement.emit(old_key)
        await _settle_email_ingress(proxy)
        assert replacement.checkpointed == [new_key, old_key]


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
        assert delivery.event.payload["message_id"] == key
        assert await backend.fetch_val("SELECT id FROM channel_messages") == delivery.event.source_event_id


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
        assert delivery.event.payload["message_id"] == new_key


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
@pytest.mark.parametrize("privacy", [None, "ephemeral"], ids=["normal", "ephemeral"])
async def test_email_replay_after_lost_ack_reuses_admission(cursor_email_channel, registration, privacy, caplog):
    key = "email:mailbox:lost-ack"
    async with cursor_email_channel(privacy=privacy, **registration) as (proxy, backend, dispatcher):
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
        assert await backend.fetch_val("SELECT COUNT(*) FROM channel_messages") == (0 if privacy else 1)
        assert "Failed to log channel message" not in caplog.text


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


async def test_unbound_legacy_email_stops_producer_with_checkpoint_pending(cursor_email_channel, caplog):
    from kestrel_sovereign.features.channels.models import ChannelMessage
    from kestrel_sovereign.signals.sources.channels import build_signal_for_channel_message

    key = "old-notice@private-mailbox.example"
    async with cursor_email_channel(privacy="ephemeral", receive_only=True) as (proxy, backend, dispatcher):
        client = proxy._client
        message = ChannelMessage.from_dict(client.message(key))
        await dispatcher.dispatch_signal(
            build_signal_for_channel_message(message, proxy.agent.did), source_event_id=key,
        )
        await client.emit(key)
        await asyncio.wait_for(
            asyncio.gather(*proxy._event_ingress_tasks, return_exceptions=True), timeout=5,
        )
        assert proxy._terminal_lifecycle_latched
        assert "Pausing isolated email ingress" in caplog.text
        assert client.pending == {key}
        assert client.ack_attempts == []
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        await proxy.shutdown()
        assert client.stopped


@pytest.mark.timeout(8)
async def test_reload_releases_gate_for_email_cognition_tool(cursor_email_channel, monkeypatch):
    key = "email:mailbox:reload-tool"
    async with cursor_email_channel(privacy="ephemeral", receive_only=True) as (proxy, _, _):
        first = proxy._client
        cognition_started = asyncio.Event()
        gate_closed = asyncio.Event()

        async def process(_prompt):
            cognition_started.set()
            await gate_closed.wait()
            await proxy.call_isolated_tool("ping", {"text": "from email"})

        async def close_gate():
            await proxy._close_traffic_gate_admission()
            gate_closed.set()
            await proxy._traffic_gate.drain()

        proxy.agent.process_input = process
        monkeypatch.setattr(proxy, "_close_traffic_gate", close_gate)
        await first.emit(key)
        await asyncio.wait_for(cognition_started.wait(), 2)
        # On the defective path reload can't drain until the tool runs, and
        # the tool can't acquire admission until reload reopens the gate.
        await asyncio.wait_for(proxy.reload(), 2)
        await _settle_email_ingress(proxy)
        assert first.ack_attempts == []
        await proxy._client.emit(key)
        await _settle_email_ingress(proxy)
        assert proxy._client.checkpointed == [key]


@pytest.mark.timeout(12)
async def test_supervised_email_replacement_accepts_notice_while_old_turn_runs(cursor_email_channel):
    old_key = "email:mailbox:waiting-old-turn"
    new_key = "email:mailbox:replacement-notice"
    async with cursor_email_channel(privacy="ephemeral", receive_only=True) as (proxy, _, _):
        client = proxy._client
        old_started = asyncio.Event()
        finish_old = asyncio.Event()

        async def process(prompt):
            if old_key in prompt:
                old_started.set()
                await finish_old.wait()

        proxy.agent.process_input = process
        await client.emit(old_key)
        try:
            await asyncio.wait_for(old_started.wait(), 3)
            client.restart_notice = new_key
            await asyncio.wait_for(client.replacement_sent.wait(), 5)
            client.finish_start.set()
            async with asyncio.timeout(2):
                while client.checkpointed != [new_key]:
                    await asyncio.sleep(0.01)
        finally:
            client.finish_start.set()
            finish_old.set()
        await _settle_email_ingress(proxy)
        assert client.pending == {old_key}
        assert client.ack_attempts == [(2, new_key)]
