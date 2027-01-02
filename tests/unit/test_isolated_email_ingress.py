"""Drive an isolated email producer through Core with a temporary durable ledger."""

import asyncio
import importlib
import json
import os
import shutil
import sys
import venv
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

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
        self.host_ingress_capabilities = HostIngressCapabilities(names=(self.ack_handler, "email-inbound-retry"))
        self.pending = set()
        self.checkpointed = []
        self.ack_attempts = []
        self.retry_attempts = []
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

    async def emit(self, key, *, handler=None, ack_key=None, retry=True):
        self.pending.add(key)
        handler = self.event_handler if handler is None else handler
        await handler({
            "type": "channel.inbound",
            "payload": {
                "message": self.message(key),
                **({"_host_ingress_retry": {
                    "name": "email-inbound-retry", "payload": {"dedupe_key": key},
                }} if retry else {}),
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
        if name == "email-inbound-retry":
            self.retry_attempts.append(payload["dedupe_key"])
            return {"status": "ok", "http_status": 200, "state": "retrying"}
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
        cached_distribution=None, bin_override=False,
        distribution="kestrel-channel-email", allowed_senders=None, **registration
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
                _cfg_runtime(), distribution=distribution,
                service="kestrel_channel_email.service:main", venv=str(child_env),
            ),
            client_factory=make_client,
        )
        # The facade is synthetic. Leave this prebuilt metadata-only venv as
        # supplied, and exercise Core's real metadata probe at launch.
        monkeypatch.setattr(proxy, "_ensure_venv_without_blocking_event_loop", AsyncMock())
        config = {"enabled": True, "disabled_skills": []}
        if allowed_senders is not None:
            config["allowed_senders"] = allowed_senders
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


async def _wait_for_email_gate_to_reopen(proxy):
    async with asyncio.timeout(3):
        while proxy._traffic_gate.closed:
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("case", ["failed-blocks", "abandon-switches", "abandoned-replay", "operator-only"])
async def test_email_abandonment_is_an_explicit_privacy_exit(
    cursor_email_channel, native_tool_effect_agent, monkeypatch, case,
):
    from types import SimpleNamespace

    from fastapi import HTTPException
    from kestrel_sovereign.auth import CallerContext
    from kestrel_sovereign.endpoints.agent import set_privacy_mode
    from kestrel_sovereign.features.health.checks import check_operator_signal_audit_log, check_signal_audit_log

    async with cursor_email_channel(receive_only=True) as (proxy, backend, dispatcher):
        first = proxy._client
        key = "email:abandon@private.example"
        calls = AsyncMock()
        proxy.agent.process_input = calls
        assert (await proxy._route_validated_inbound(
            first.message(key), cursor_owned_protocol=True,
        )).durably_admitted
        [delivery] = await dispatcher.list_durable_deliveries()
        await backend.execute(
            "UPDATE durable_signal_deliveries SET status = 'failed' WHERE event_id = ?",
            (delivery.event.event_id,),
        )
        agent = await native_tool_effect_agent(did="did:test:email-abandon")
        agent.dispatcher = dispatcher
        agent.features[proxy.name] = proxy
        monkeypatch.setattr(
            type(proxy.agent), "privacy_config",
            property(lambda _: get_privacy_preset(agent.privacy_mode.value)), raising=False,
        )

        def request(*, abandon=False, operator=True, scoped=True):
            caller = CallerContext.sovereign() if operator else CallerContext.authenticated("viewer")
            payload = {"mode": "isolated"}
            if abandon:
                payload["abandon_failed_email_event"] = delivery.event.event_id
            return SimpleNamespace(
                state=SimpleNamespace(caller=caller, agent=agent if scoped else None),
                app=SimpleNamespace(state=SimpleNamespace(agent_manager=object(), agent=agent)),
                json=AsyncMock(return_value=payload),
            )

        if case == "operator-only":
            for denied in (request(abandon=True, operator=False), request(abandon=True, scoped=False)):
                with pytest.raises(HTTPException) as rejected:
                    await set_privacy_mode(denied)
                assert rejected.value.status_code == 403
            assert await backend.fetch_val("SELECT status FROM durable_signal_deliveries") == "failed"
            return

        with pytest.raises(HTTPException) as blocked:
            await set_privacy_mode(request())
        assert blocked.value.status_code == 409
        assert agent.privacy_mode.value == "normal"
        assert proxy._client is first
        assert not first.ack_attempts
        if case == "failed-blocks":
            return

        result = await set_privacy_mode(request(abandon=True))
        assert result["success"] and result["mode"] == "isolated"
        assert result["abandoned_email_event"] == delivery.event.event_id
        assert proxy._client is not first
        assert await backend.fetch_val("SELECT status FROM durable_signal_deliveries") == "abandoned"
        summary = await check_signal_audit_log(proxy.agent)
        detail = await check_operator_signal_audit_log(proxy.agent, settlements_only=True)
        assert summary["details"]["abandoned_email_delivery_count"] == 1
        assert delivery.event.event_id not in str(summary)
        assert detail["details"]["abandoned_email_deliveries"] == [
            {"message_reference": delivery.event.event_id},
        ]
        assert key not in str(detail) and "Synthetic inbox notice" not in str(detail)
        if case == "abandoned-replay":
            legacy = await proxy._route_inbound(first.message(key))
            assert legacy.disposition.value == "abandoned"
            assert not legacy.durably_admitted
            replacement = proxy._client
            result = await set_privacy_mode(SimpleNamespace(
                state=request().state, app=request().app, json=AsyncMock(return_value={"mode": "normal"}),
            ))
            assert result["success"]
            cursor = proxy._client
            assert cursor is not replacement
            replay = await proxy._route_validated_inbound(first.message(key), cursor_owned_protocol=True)
            assert replay.disposition.value == "abandoned"
            assert not replay.durably_admitted
            await cursor.emit(key)
            await _settle_email_ingress(proxy)
            assert cursor.retry_attempts == [key]
            assert not cursor.ack_attempts and cursor.pending == {key}
        assert await backend.fetch_val("SELECT COUNT(*) FROM durable_signal_events") == 1
        calls.assert_awaited_once()


@pytest.mark.timeout(8)
async def test_legacy_commit_wait_is_bounded_outside_traffic_gate(cursor_email_channel, monkeypatch, tmp_path):
    from kestrel_sovereign.features.channels import feature

    monkeypatch.setattr(feature, "EMAIL_SETTLEMENT_TIMEOUT_SECONDS", 0.2)
    async with cursor_email_channel(receive_only=True, declares_ack=False) as (proxy, _, dispatcher):
        entered = asyncio.Event()
        release = asyncio.Event()
        dispatch = dispatcher.dispatch_signal

        async def delayed_dispatch(*args, **kwargs):
            entered.set()
            await release.wait()
            return await dispatch(*args, **kwargs)

        monkeypatch.setattr(dispatcher, "dispatch_signal", delayed_dispatch)
        child = proxy._client
        await child.event_handler({"type": "channel.inbound", "payload": child.message("email:slow-commit")})
        await asyncio.wait_for(entered.wait(), 2)
        declaration = next(tmp_path.glob("child-venv/**/kestrel_channel_email-*.dist-info")) / "entry_points.txt"
        declaration.write_text(
            "[kestrel.host_runtime_capabilities]\n"
            "channel-inbound-acknowledgement-v1 = kestrel_channel_email.service:main\n"
        )

        transition = asyncio.create_task(proxy.reload())
        try:
            await asyncio.sleep(0.1)
            assert not transition.done(), "The bounded wait should give the original dispatch time to commit"
            async with proxy._traffic_gate.admit(wait_for_open=False):
                assert proxy._client is child
            with pytest.raises(RuntimeError, match="outstanding email dispatches") as refused:
                await asyncio.wait_for(asyncio.shield(transition), 1)
            assert refused.value.retryable
            assert not release.is_set()
            assert not proxy._traffic_gate.closed and proxy._client is child
        finally:
            release.set()
            await asyncio.gather(transition, return_exceptions=True)


@pytest.mark.parametrize("trigger", [
    "privacy", "declaration", "ack-only", "supervised", "supervised-declaration", "re-enable",
])
@pytest.mark.parametrize("initial_cursor", [False, True], ids=["legacy-to-cursor", "cursor-to-legacy"])
@pytest.mark.timeout(20)
async def test_email_routing_boundary_waits_for_previous_dispatches(
    cursor_email_channel, native_tool_effect_agent, monkeypatch, tmp_path, trigger, initial_cursor,
):
    from kestrel_sovereign.privacy import PrivacyMode

    marker = "_kestrel_host_runtime_capabilities"
    key = "email:routing-boundary"
    calls = AsyncMock()
    started = asyncio.Event()
    release = asyncio.Event()
    crossed = asyncio.Event()
    health_attempted = asyncio.Event()
    supervised = False
    switching = False
    pair_available = initial_cursor or trigger != "ack-only"

    class BoundaryClient(CursorEmailClient):
        async def start(self):
            await super().start()
            if not pair_available:
                self.host_ingress_capabilities = HostIngressCapabilities(names=(self.ack_handler,))
            if switching and (marker in self.kwargs["config"]) is not initial_cursor:
                crossed.set()

        async def health(self):
            if supervised:
                health_attempted.set()
            return not supervised or self is not first

    initial_mode = "normal" if initial_cursor or trigger not in {"privacy", "supervised"} else "isolated"
    declared = initial_cursor or trigger in {"privacy", "supervised", "ack-only"}
    async with cursor_email_channel(
        privacy=initial_mode, declares_ack=declared, client_type=BoundaryClient, receive_only=True,
    ) as (proxy, backend, dispatcher):
        first = proxy._client
        proxy.agent.process_input = calls
        assert (marker in first.kwargs["config"]) is initial_cursor
        dispatch = dispatcher.dispatch_signal

        async def delay_legacy_commit(*args, **kwargs):
            started.set()
            await release.wait()
            return await dispatch(*args, **kwargs)

        if initial_cursor:
            # Set up an unresolved receipt after one turn, with no wire ACK.
            first.pending.add(key)
            assert (await proxy._route_validated_inbound(
                first.message(key), cursor_owned_protocol=True,
            )).durably_admitted
            await backend.execute("UPDATE durable_signal_deliveries SET status = 'failed'")
        else:
            monkeypatch.setattr(dispatcher, "dispatch_signal", delay_legacy_commit)
            await first.event_handler({"type": "channel.inbound", "payload": first.message(key)})
            await asyncio.wait_for(started.wait(), 3)
            assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 0

        declaration = next(tmp_path.glob("child-venv/**/kestrel_channel_email-*.dist-info")) / "entry_points.txt"
        next_mode = PrivacyMode.ISOLATED if initial_cursor else PrivacyMode.NORMAL
        if trigger == "privacy":
            agent = await native_tool_effect_agent(did="did:test:email-boundary")
            agent._privacy_mode = PrivacyMode(initial_mode)
            agent.storage.set_privacy_mode(agent._privacy_mode)
            agent.privacy_agent.set_mode(agent._privacy_mode)
            agent.dispatcher = dispatcher
            agent.features[proxy.name] = proxy
            monkeypatch.delattr(proxy.agent, "privacy_config")
            monkeypatch.setattr(
                type(proxy.agent), "privacy_config",
                property(lambda _: get_privacy_preset(agent._privacy_mode.value)), raising=False,
            )
        elif trigger in {"declaration", "supervised-declaration", "re-enable"}:
            if initial_cursor:
                declaration.unlink()
            else:
                declaration.write_text(
                    "[kestrel.host_runtime_capabilities]\n"
                    "channel-inbound-acknowledgement-v1 = kestrel_channel_email.service:main\n"
                )
        elif trigger == "ack-only":
            pair_available = not initial_cursor

        async def change_routing():
            if trigger == "privacy":
                result = await agent.set_privacy_mode_with_effects(next_mode)
                if result.requires_confirmation:
                    result = await agent.confirm_privacy_transition()
                return result
            if trigger == "re-enable" or proxy._client is None:
                await proxy.initialize()
            else:
                await proxy.reload()

        switching = True
        try:
            if trigger == "re-enable":
                await proxy.shutdown()
            if trigger.startswith("supervised"):
                if trigger == "supervised":
                    proxy.agent.privacy_config = get_privacy_preset(next_mode.value)
                supervised = True
                await asyncio.wait_for(health_attempted.wait(), 3)
                # Let this health cycle reach the proposed replacement.
                try:
                    await asyncio.wait_for(crossed.wait(), 1.5)
                except TimeoutError:
                    pass
            else:
                try:
                    result = await change_routing()
                except RuntimeError as error:
                    assert getattr(error, "retryable", False), str(error)
                else:
                    if trigger == "privacy":
                        assert result.retryable_conflict
                        assert agent.privacy_mode is PrivacyMode(initial_mode)
            assert not crossed.is_set(), "Opposite routing started before the old dispatch settled"
            assert not first.checkpointed
            if initial_cursor:
                assert first.pending == {key}
        finally:
            release.set()

        if initial_cursor:
            # The test models an operator resolving the failed receipt after the refusal.
            await backend.execute("UPDATE durable_signal_deliveries SET status = 'acknowledged'")
        else:
            async with asyncio.timeout(5):
                while not calls.await_count:
                    await asyncio.sleep(0.01)
        if trigger.startswith("supervised"):
            await asyncio.wait_for(crossed.wait(), 7)
            await _wait_for_email_gate_to_reopen(proxy)
        else:
            result = await change_routing()
            if trigger == "privacy":
                assert result.applied
        replacement = proxy._client
        assert replacement is not first
        assert (marker in replacement.kwargs["config"]) is not initial_cursor
        if initial_cursor:
            await replacement.event_handler({"type": "channel.inbound", "payload": replacement.message(key)})
        else:
            await replacement.emit(key)
        await asyncio.wait_for(
            asyncio.gather(*proxy._event_ingress_tasks, return_exceptions=True), timeout=5,
        )
        await _settle_email_ingress(proxy)
        assert not replacement.checkpointed
        if not initial_cursor:
            assert replacement.pending == {key}
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        calls.assert_awaited_once()


@pytest.mark.parametrize(("lifecycle", "callback"), [
    ("initialize", "event_handler"),
    ("initialize", "notification_handler"),
    ("initialize", "on_event"),
    ("re-enable", "event_handler"),
    ("re-enable", "set_event_handler"),
    ("re-enable", "add_event_handler"),
    ("re-enable", "subscribe"),
    ("re-enable", "on_event"),
    ("reload", "event_handler"),
    ("reload", "on_event"),
    ("cold-wake", "notification_handler"),
    ("fenced-config-recovery", "event_handler"),
    ("supervised-recovery", "notification_handler"),
    ("supervised-recovery", "registered-handler"),
    ("closed-gate", "registered-handler"),
], ids=lambda value: value)
@pytest.mark.timeout(15)
async def test_email_prepublication_ingress_waits_for_its_incarnation(
    cursor_email_channel, monkeypatch, lifecycle, callback,
):
    key = "email:prepublication"
    armed = lifecycle == "initialize"

    class EarlyEmailClient(CursorEmailClient):
        async def start(self):
            if self.starts == 0 and armed and callback in self.kwargs:
                await self.emit(key, handler=self.kwargs[callback])
                assert not self.ack_attempts and not self.retry_attempts
            if self.starts == 1 and self.restart_notice is not None:
                self.starts += 1
                raise RuntimeError("synthetic failed supervised restart")
            await super().start()

        async def on_event(self, handler):
            super().on_event(handler)
            if armed and callback in {"on_event", "set_event_handler", "add_event_handler", "subscribe"}:
                await self.emit(key, handler=handler)
                assert not self.ack_attempts and not self.retry_attempts

        async def emit(self, notice, *, handler=None, **kwargs):
            if self.starts > 1 and callback == "notification_handler":
                handler = self.kwargs[callback]
            await super().emit(notice, handler=handler, **kwargs)

        async def health(self):
            return self.restart_notice is None or self.starts > 2

    if callback in {"set_event_handler", "add_event_handler", "subscribe"}:
        setattr(EarlyEmailClient, callback, EarlyEmailClient.on_event)

    async with cursor_email_channel(receive_only=True, client_type=EarlyEmailClient) as (
        proxy, _, dispatcher,
    ):
        armed = True
        initial = proxy._client
        if lifecycle == "re-enable":
            await proxy.shutdown()
            await proxy.initialize()
        elif lifecycle == "reload":
            await proxy.reload()
        elif lifecycle == "cold-wake":
            with monkeypatch.context() as retirement:
                # Model an idle generation before its replacement becomes an inbound producer.
                retirement.setattr(proxy, "_owns_inbound_producer", lambda: False)
                retirement.setattr(proxy, "_idle_timeout_seconds", 0)
                assert await proxy._retire_idle_generation(
                    expected_activity_generation=proxy._activity_generation,
                    expected_last_used=proxy._last_used_monotonic,
                )
            await proxy._wake_idle_runtime()
        elif lifecycle == "fenced-config-recovery":
            from kestrel_sovereign.features.isolated_runtime import _ConfigTransition

            config = dict(proxy._host_config)
            async with proxy._reload_lock:
                await proxy._close_traffic_gate()
                await proxy._recover_fenced_transition_uninterrupted(_ConfigTransition(
                    active_config=config, next_config=config, persistent=False, storage=None,
                    expected_properties=None, staged_properties=None, promoted_properties=None,
                ))
                await proxy._finalize_external_ingress_transition(None)
        elif lifecycle == "supervised-recovery":
            initial.restart_notice = key
            try:
                await asyncio.wait_for(initial.replacement_sent.wait(), 8)
                assert proxy._traffic_gate.closed
                assert proxy._authoritative_inbound_channel_type() is None
                assert await dispatcher.list_durable_deliveries() == []
                assert not initial.ack_attempts and not initial.retry_attempts
            finally:
                initial.finish_start.set()
            await _wait_for_email_gate_to_reopen(proxy)
        elif lifecycle == "closed-gate":
            await proxy._close_traffic_gate()
            await initial.emit(key)
            assert await dispatcher.list_durable_deliveries() == []
            assert not initial.ack_attempts and not initial.retry_attempts
            await proxy._reopen_traffic_gate()

        await _settle_email_ingress(proxy)
        client = proxy._client
        assert client.checkpointed == [key]
        assert client.ack_attempts == [(client.starts, key)]
        assert client.retry_attempts == []
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.event.payload["message_id"] == key


async def test_repackaged_telegram_with_valid_pair_uses_durable_routing(cursor_email_channel):
    from tests.unit.test_isolated_feature_runtime import _acknowledged_telegram_event

    class RepackagedTelegramClient(CursorEmailClient):
        ack_handler = "telegram-polling-ack"

        @property
        def capabilities(self):
            return {"channel": {"channel_type": "telegram", "send_tool": "telegram_send"}}

        async def start(self):
            self.host_ingress_capabilities = HostIngressCapabilities(
                names=(self.ack_handler, "telegram-polling-nack"),
            )
            await super().start()

    async with cursor_email_channel(
        client_type=RepackagedTelegramClient, distribution="repackaged-telegram",
        allowed_senders=["555"],
    ) as (proxy, _, dispatcher):
        key = "telegram:v2:bot:42:update:902"
        client = proxy._client
        client.pending.add(key)
        assert proxy._authoritative_inbound_channel_type() == "telegram"
        await client.event_handler(_acknowledged_telegram_event(key))
        await _settle_email_ingress(proxy)
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.event.source_event_id == key
        assert client.checkpointed == [key]


async def test_email_replay_retries_when_privacy_changes_at_persistence_gate(
    cursor_email_channel, monkeypatch, tmp_path,
):
    from kestrel_sovereign.features.channels.models import ChannelMessage
    from kestrel_sovereign.signals.durable import DurableSignalStore
    from kestrel_sovereign.signals.sources.channels import build_signal_for_channel_message

    key = "email:legacy-before-privacy-transition"
    with monkeypatch.context() as bootstrap:
        bootstrap.setattr(DurableSignalStore, "_initialize_legacy_email_upgrade", AsyncMock())
        backend, agent, dispatcher = await _channel_dispatcher(tmp_path / "synthetic-email.db", _TEST_AGENT_DID)
    try:
        message = ChannelMessage.from_dict(CursorEmailClient.message(key))
        await dispatcher._durable_store.persist_signal(
            build_signal_for_channel_message(message, agent.did),
            agent_id=agent.did, source_event_id=key, retention_days=1,
        )
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)

    async with cursor_email_channel(receive_only=True) as (proxy, backend, dispatcher):
        client = proxy._client
        proxy.agent.process_input = AsyncMock()
        looked_up = asyncio.Event()
        lookup = dispatcher.get_email_delivery_for_source_events

        async def read_receipt(*args, **kwargs):
            result = await lookup(*args, **kwargs)
            looked_up.set()
            return result

        monkeypatch.setattr(dispatcher, "get_email_delivery_for_source_events", read_receipt)
        async with proxy.agent._get_durable_persistence_gate().exclusive():
            await client.emit(key)
            await asyncio.wait_for(looked_up.wait(), 3)
            proxy.agent.privacy_config = get_privacy_preset("isolated")
        await asyncio.wait_for(
            asyncio.gather(*proxy._event_ingress_tasks, return_exceptions=True), timeout=5,
        )
        await _settle_email_ingress(proxy)
        assert client.retry_attempts == [key]
        assert client.pending == {key}
        assert not client.ack_attempts
        assert not proxy._terminal_lifecycle_latched
        proxy.agent.process_input.assert_not_awaited()
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 1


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


async def test_email_deferred_slot_survives_replacement(cursor_email_channel, monkeypatch):
    old_key = "email:mailbox:old-deferred"
    async with cursor_email_channel(receive_only=True) as (proxy, backend, dispatcher):
        previous = proxy._client
        close_gate = proxy._close_traffic_gate
        register_handler = proxy._register_event_handler

        async def notice_from_old_child():
            await close_gate()
            await previous.emit(old_key)
            await asyncio.gather(*proxy._event_ingress_tasks)
            assert previous.pending == {old_key}
            assert await dispatcher.list_durable_deliveries() == []

        async def notice_from_replacement(child):
            await register_handler(child)
            assert proxy._traffic_gate.closed
            await child.emit(old_key)
            await asyncio.gather(*proxy._event_ingress_tasks)
            assert child.pending == {old_key}
            assert await dispatcher.list_durable_deliveries() == []

        monkeypatch.setattr(proxy, "_close_traffic_gate", notice_from_old_child)
        monkeypatch.setattr(proxy, "_register_event_handler", notice_from_replacement)
        await proxy.reload()
        await _settle_email_ingress(proxy)

        replacement = proxy._client
        assert replacement is not previous
        assert replacement.checkpointed == [old_key]
        assert replacement.ack_attempts == [(1, old_key)]
        assert previous.pending == {old_key}
        assert previous.ack_attempts == []
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.event.payload["message_id"] == old_key
        assert await backend.fetch_val("SELECT id FROM channel_messages") == delivery.event.source_event_id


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


@pytest.mark.timeout(15)
async def test_email_defers_notice_until_failed_supervised_restart_restores_bridge(cursor_email_channel):
    class RecoveringEmailClient(CursorEmailClient):
        attempts = 0

        async def start(self):
            self.attempts += 1
            if self.attempts == 2:
                raise RuntimeError("synthetic supervised start failure")
            await super().start()

    key = "email:mailbox:bridge-recovery"
    async with cursor_email_channel(receive_only=True, client_type=RecoveringEmailClient) as (
        proxy, _, dispatcher,
    ):
        client = proxy._client
        client.restart_notice = key
        try:
            await asyncio.wait_for(client.replacement_sent.wait(), timeout=10)
            assert proxy._authoritative_inbound_channel_type() is None
            assert proxy._traffic_gate.closed
            assert await dispatcher.list_durable_deliveries() == []
            assert not client.ack_attempts and not client.retry_attempts
        finally:
            client.finish_start.set()
        await _wait_for_email_gate_to_reopen(proxy)
        await _settle_email_ingress(proxy)
        assert client.checkpointed == [key]
        assert client.ack_attempts == [(2, key)]
        assert not client.retry_attempts
        [delivery] = await dispatcher.list_durable_deliveries()
        assert delivery.event.payload["message_id"] == key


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
        await _wait_for_email_gate_to_reopen(proxy)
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
        await _wait_for_email_gate_to_reopen(proxy)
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
        assert client.retry_attempts == ([key] if refusal in {"storage", "disabled"} else [])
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
async def test_email_replay_after_lost_ack_reuses_admission(cursor_email_channel, registration, caplog):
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
        assert "Failed to log channel message" not in caplog.text


async def test_unbound_legacy_email_stops_producer_with_checkpoint_pending(cursor_email_channel, caplog):
    from kestrel_sovereign.features.channels.models import ChannelMessage
    from kestrel_sovereign.signals.sources.channels import build_signal_for_channel_message

    key = "old-notice@private-mailbox.example"
    async with cursor_email_channel(receive_only=True) as (proxy, backend, dispatcher):
        client = proxy._client
        message = ChannelMessage.from_dict(client.message(key))
        await dispatcher._durable_store.persist_signal(
            build_signal_for_channel_message(message, proxy.agent.did),
            agent_id=proxy.agent.did, source_event_id=key, retention_days=1,
        )
        assert await backend.fetch_val("SELECT count(*) FROM signal_log") == 0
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
    async with cursor_email_channel(receive_only=True) as (proxy, _, _):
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
    async with cursor_email_channel(receive_only=True) as (proxy, _, _):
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
            client.restart_notice = old_key
            await asyncio.wait_for(client.replacement_sent.wait(), 5)
            client.finish_start.set()
            assert client.pending == {old_key}
            assert client.ack_attempts == []
        finally:
            client.finish_start.set()
            finish_old.set()
        await _settle_email_ingress(proxy)
        async with asyncio.timeout(3):
            while not client.checkpointed:
                await asyncio.sleep(0.01)
        assert client.pending == set()
        assert client.ack_attempts == [(2, old_key)]


@pytest.mark.parametrize("privacy", ["ephemeral", "isolated", "deidentified"])
async def test_volatile_email_dispatches_a_legacy_turn_without_a_cursor(
    cursor_email_channel, privacy, caplog
):
    key = "email:volatile"
    async with cursor_email_channel(privacy=privacy, receive_only=True) as (proxy, backend, dispatcher):
        client = proxy._client
        handled = asyncio.Event()

        async def process(prompt):
            assert "Synthetic inbox notice" in prompt
            handled.set()

        proxy.agent.process_input = process
        assert "_kestrel_host_runtime_capabilities" not in client.kwargs["config"]
        await client.event_handler({"type": "channel.inbound", "payload": client.message(key)})
        await asyncio.wait_for(handled.wait(), 1)
        await _settle_email_ingress(proxy)
        await proxy._close_traffic_gate()
        try:
            await client.event_handler({
                "type": "channel.inbound", "payload": client.message("email:during-reload"),
            })
            assert "Legacy email notification can be missed during restart" in caplog.text
        finally:
            await proxy._reopen_traffic_gate()
        assert client.ack_attempts == []
        assert await dispatcher.list_durable_deliveries() == []
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        assert await backend.fetch_val("SELECT count(*) FROM channel_messages") == 0
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_email_legacy_settlements") == 0
        assert [record.getMessage() for record in caplog.records if key in record.getMessage()] == [
            f"No inbound router configured; dropping message id={key} from channel=email",
        ]


@pytest.mark.timeout(12)
async def test_email_pending_replay_subscribes_after_reload(cursor_email_channel):
    async with cursor_email_channel(receive_only=True) as (proxy, backend, _):
        first = proxy._client
        key = "email:pending-replay"
        started = asyncio.Event()
        release = asyncio.Event()
        calls = []

        async def process(prompt):
            calls.append(prompt)
            started.set()
            await release.wait()

        proxy.agent.process_input = process
        await first.emit(key)
        try:
            await asyncio.wait_for(started.wait(), 5)
            await proxy.reload()
            replacement = proxy._client
            await replacement.emit(key)
            await asyncio.sleep(0.05)
            assert not first.ack_attempts
            assert replacement.pending == {key}
        finally:
            release.set()
        await _settle_email_ingress(proxy)
        assert replacement.checkpointed == [key]
        assert not first.ack_attempts
        assert len(calls) == 1
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 1


async def test_generic_ack_channel_uses_legacy_router(cursor_email_channel):
    async with cursor_email_channel(receive_only=True, distribution="example-generic-bridge") as (
        proxy, _, dispatcher,
    ):
        channel = proxy.agent.features["ChannelFeature"]
        channel.registry.route_message = AsyncMock()
        await proxy._client.emit("generic-key")
        await _settle_email_ingress(proxy)
        channel.registry.route_message.assert_awaited_once()
        assert await dispatcher.list_durable_deliveries() == []


@pytest.mark.timeout(10)
async def test_email_settlement_timeout_retries_without_discarding_receipt(
    cursor_email_channel, monkeypatch
):
    from kestrel_sovereign.features.channels import feature

    monkeypatch.setattr(feature, "EMAIL_SETTLEMENT_TIMEOUT_SECONDS", 0.15, raising=False)
    async with cursor_email_channel(receive_only=True) as (proxy, backend, _):
        reload = AsyncMock()
        monkeypatch.setattr(proxy, "reload", reload)
        client = proxy._client
        key = "email:retry"
        started = asyncio.Event()
        release = asyncio.Event()
        calls = []

        async def process(prompt):
            calls.append(prompt)
            started.set()
            await release.wait()

        proxy.agent.process_input = process
        await client.emit(key)
        try:
            await asyncio.wait_for(started.wait(), 5)
            await _settle_email_ingress(proxy)
            assert client.retry_attempts == [key]
            assert client.pending == {key}
            assert not client.ack_attempts
            reload.assert_not_awaited()
        finally:
            release.set()
        async with asyncio.timeout(5):
            while await backend.fetch_val("SELECT status FROM durable_signal_deliveries") != "acknowledged":
                await asyncio.sleep(0.01)
        await client.emit(key)
        await _settle_email_ingress(proxy)
        assert client.checkpointed == [key]
        assert len(calls) == 1


@pytest.mark.parametrize("initial,target", [("normal", "isolated"), ("isolated", "normal")])
async def test_email_privacy_switch_renegotiates_offer(
    cursor_email_channel, native_tool_effect_agent, monkeypatch, initial, target
):
    from kestrel_sovereign.privacy import PrivacyMode

    async with cursor_email_channel(receive_only=True) as (proxy, backend, _):
        calls = []

        async def process(prompt):
            calls.append(prompt)

        proxy.agent.process_input = process
        key = "email:mode-switch-replay"
        await proxy._client.emit(key)
        await _settle_email_ingress(proxy)
        assert proxy._client.checkpointed == [key]
        agent = await native_tool_effect_agent(did="did:test:email-renegotiation")
        agent._privacy_mode = PrivacyMode(initial)
        agent.storage.set_privacy_mode(PrivacyMode(initial))
        agent.privacy_agent.set_mode(PrivacyMode(initial))
        monkeypatch.setattr(
            type(proxy.agent), "privacy_config",
            property(lambda _: get_privacy_preset(agent._privacy_mode.value)), raising=False,
        )
        await proxy.reload()
        agent.features[proxy.name] = proxy
        before = proxy._client
        result = await agent.set_privacy_mode_with_effects(PrivacyMode(target))
        if result.requires_confirmation:
            result = await agent.confirm_privacy_transition()
        assert result.applied
        assert proxy._client is not before
        offered = "_kestrel_host_runtime_capabilities" in proxy._client.kwargs["config"]
        assert offered is (target == "normal")
        client = proxy._client
        if offered:
            await client.emit(key)
            await _settle_email_ingress(proxy)
            assert client.checkpointed == [key]
        else:
            channel = proxy.agent.features["ChannelFeature"]
            channel.registry.route_message = AsyncMock()
            await client.event_handler({"type": "channel.inbound", "payload": client.message(key)})
            await _settle_email_ingress(proxy)
            channel.registry.route_message.assert_not_awaited()
            assert not client.ack_attempts
        assert len(calls) == 1
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 1


@pytest.mark.timeout(10)
async def test_email_buffered_expiry_completes_only_after_publication(cursor_email_channel, monkeypatch):
    from kestrel_sovereign.features.channels import feature

    monkeypatch.setattr(feature, "EMAIL_SETTLEMENT_TIMEOUT_SECONDS", 0.15, raising=False)
    async with cursor_email_channel(receive_only=True) as (proxy, backend, _):
        client = proxy._client
        key = "email:deferred-retry"
        await proxy._close_traffic_gate()
        try:
            await client.emit(key, retry=True)
            await asyncio.sleep(0.2)
            assert not client.retry_attempts and not client.ack_attempts
            assert client.pending == {key}
            assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 0
        finally:
            await proxy._reopen_traffic_gate()
        await _settle_email_ingress(proxy)
        assert client.retry_attempts == [key]
        assert client.pending == {key}
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 0

        await client.emit(key)
        await _settle_email_ingress(proxy)
        assert client.checkpointed == [key]
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 1


async def test_pre_upgrade_unverified_legacy_email_wire_acknowledges_without_admission(
    cursor_email_channel, monkeypatch, tmp_path,
):
    from kestrel_sovereign.features.channels.models import ChannelMessage
    from kestrel_sovereign.signals.durable import DurableSignalStore
    from kestrel_sovereign.signals.sources.channels import build_signal_for_channel_message

    key = "mail-from-before-upgrade@example.test"
    with monkeypatch.context() as bootstrap:
        bootstrap.setattr(DurableSignalStore, "_initialize_legacy_email_upgrade", AsyncMock(), raising=False)
        backend, agent, dispatcher = await _channel_dispatcher(tmp_path / "synthetic-email.db", _TEST_AGENT_DID)
    try:
        message = ChannelMessage.from_dict(CursorEmailClient.message(key))
        await dispatcher._durable_store.persist_signal(
            build_signal_for_channel_message(message, agent.did),
            agent_id=agent.did, source_event_id=key, retention_days=1,
        )
    finally:
        await dispatcher.shutdown_durable_delivery()
        await _close(backend, agent)

    async with cursor_email_channel(receive_only=True) as (proxy, backend, dispatcher):
        proxy.agent.process_input = AsyncMock()
        client = proxy._client
        await client.emit(key)
        await _settle_email_ingress(proxy)

        assert client.checkpointed == [key]
        assert client.pending == set()
        assert client.ack_attempts == [(1, key)]
        proxy.agent.process_input.assert_not_awaited()
        assert not await dispatcher.list_durable_deliveries()
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        assert await backend.fetch_all(
            "SELECT disposition FROM durable_signal_email_legacy_settlements"
        ) == [("unverified_legacy_settlement",)]


async def test_email_ack_only_child_starts_on_legacy_routing(cursor_email_channel, caplog):
    class AckOnlyEmailClient(CursorEmailClient):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.host_ingress_capabilities = HostIngressCapabilities(names=(self.ack_handler,))

    async with cursor_email_channel(receive_only=True, client_type=AckOnlyEmailClient) as (proxy, _, dispatcher):
        client = proxy._client
        handled = asyncio.Event()

        async def process(_prompt):
            handled.set()

        proxy.agent.process_input = process
        assert "_kestrel_host_runtime_capabilities" not in client.kwargs["config"]
        assert "ACK and retry" in caplog.text
        await client.event_handler({"type": "channel.inbound", "payload": client.message("email:ack-only")})
        await asyncio.wait_for(handled.wait(), 1)
        assert await dispatcher.list_durable_deliveries() == []


async def test_email_rejects_cursor_notice_without_retry_descriptor(cursor_email_channel):
    async with cursor_email_channel(receive_only=True) as (proxy, backend, _):
        await proxy._client.emit("email:missing-retry", retry=False)
        await _settle_email_ingress(proxy)
        assert not proxy._client.ack_attempts
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 0


async def test_email_retryable_ingress_replies_while_the_preceding_notice_is_pending(
    cursor_email_channel, monkeypatch
):
    async with cursor_email_channel(receive_only=True) as (proxy, backend, _):
        client = proxy._client
        reload = AsyncMock()
        monkeypatch.setattr(proxy, "reload", reload)
        entered = asyncio.Event()
        finish = asyncio.Event()
        finish_replies = asyncio.Event()

        async def process(_prompt):
            entered.set()
            await finish.wait()

        proxy.agent.process_input = process
        first, second = "email:busy-first", "email:busy-second"
        await client.emit(first, retry=True)
        try:
            await asyncio.wait_for(entered.wait(), 3)
            await client.emit(second, retry=True)
            await asyncio.gather(*proxy._event_ack_tasks)
            assert client.retry_attempts == [second]
            assert client.pending == {first, second}
            assert not client.ack_attempts
            assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
            reload.assert_not_called()

            call = client.call_host_ingress

            async def delay_reply(name, payload):
                await finish_replies.wait()
                return await call(name, payload)

            monkeypatch.setattr(client, "call_host_ingress", delay_reply)
            for index in range(3):
                await client.emit(f"email:busy-flood-{index}")
            assert len(proxy._event_ack_tasks) == 2
        finally:
            finish_replies.set()
            finish.set()
        await _settle_email_ingress(proxy)


@pytest.mark.parametrize("initial,target", [("normal", "isolated"), ("isolated", "normal")])
async def test_email_rechecks_privacy_between_child_start_and_publication(
    cursor_email_channel, monkeypatch, initial, target
):
    async with cursor_email_channel(privacy=initial, receive_only=True) as (proxy, _, _):
        published = proxy._publish_client
        started = proxy._start_detached_client
        candidates = []

        async def start(*args, **kwargs):
            client, tools = await started(*args, **kwargs)
            candidates.append(client)
            return client, tools

        async def register(_tools):
            proxy.agent.privacy_config = get_privacy_preset(target)

        def publish(client, tools, **kwargs):
            assert client is not candidates[0], "Published a child configured under the previous policy"
            published(client, tools, **kwargs)

        monkeypatch.setattr(proxy, "_start_detached_client", start)
        monkeypatch.setattr(proxy, "_register_replacement_permissions", register)
        monkeypatch.setattr(proxy, "_publish_client", publish)
        await proxy.reload()
        assert candidates[0].stopped
        assert proxy._client is candidates[-1]
        offered = "_kestrel_host_runtime_capabilities" in proxy._client.kwargs["config"]
        assert offered is (target == "normal")


@pytest.mark.parametrize("confirm", [False, True], ids=["set", "confirm"])
async def test_applied_privacy_reports_failed_email_restart_and_same_mode_can_retry(
    cursor_email_channel, native_tool_effect_agent, monkeypatch, confirm
):
    from types import SimpleNamespace

    from kestrel_sovereign.endpoints import agent as endpoint
    from kestrel_sovereign.privacy import PrivacyMode

    class FailOnceEmailClient(CursorEmailClient):
        fail_next = False

        async def start(self):
            if type(self).fail_next:
                type(self).fail_next = False
                raise RuntimeError("synthetic child restart refusal")
            await super().start()

    async with cursor_email_channel(receive_only=True, client_type=FailOnceEmailClient) as (proxy, _, _):
        agent = await native_tool_effect_agent(did="did:test:email-restart-retry")
        agent.features[proxy.name] = proxy
        monkeypatch.setattr(
            type(proxy.agent), "privacy_config",
            property(lambda _: get_privacy_preset(agent._privacy_mode.value)), raising=False,
        )
        monkeypatch.setattr(endpoint, "get_agent", lambda _request: agent)
        request = SimpleNamespace(json=AsyncMock(return_value={"mode": "isolated"}))
        FailOnceEmailClient.fail_next = True
        if confirm:
            agent._pending_privacy_transition = PrivacyMode.ISOLATED
            result = await endpoint.confirm_privacy_mode(request)
        else:
            result = await endpoint.set_privacy_mode(request)
        assert result["success"] is True
        assert result["mode"] == agent.privacy_mode.value == "isolated"
        assert agent.storage.privacy_mode is PrivacyMode.ISOLATED
        assert result["email_restart_failures"] == [proxy.name]
        assert "retry" in result["message"].lower()
        assert proxy._client is None

        retry = await endpoint.set_privacy_mode(request)
        assert retry["success"] is True
        assert retry["mode"] == "isolated"
        assert not retry.get("email_restart_failures")
        assert proxy._client is not None
        assert "_kestrel_host_runtime_capabilities" not in proxy._client.kwargs["config"]


async def test_privacy_retry_keeps_operator_disabled_email_runtime_stopped(
    cursor_email_channel, native_tool_effect_agent, monkeypatch,
):
    from types import SimpleNamespace

    from kestrel_sovereign.auth import CallerContext
    from kestrel_sovereign.endpoints.agent import set_privacy_mode
    from kestrel_sovereign.endpoints.features import disable_feature

    started = []
    polls = []

    class PollingEmailClient(CursorEmailClient):
        fail_next_start = False

        async def start(self):
            if type(self).fail_next_start:
                type(self).fail_next_start = False
                raise RuntimeError("synthetic email relaunch failed")
            await super().start()
            started.append(self)

        async def on_event(self, handler):
            super().on_event(handler)
            polls.append(self)
            await handler({
                "type": "channel.inbound",
                "payload": self.message(f"email:poll:{len(polls)}"),
            })

    async with cursor_email_channel(receive_only=True, client_type=PollingEmailClient) as (proxy, _, _):
        agent = await native_tool_effect_agent(did="did:test:disabled-email-privacy-retry")
        agent.features[proxy.name] = proxy
        monkeypatch.setattr(
            type(proxy.agent), "privacy_config",
            property(lambda _: get_privacy_preset(agent.privacy_mode.value)), raising=False,
        )
        request = SimpleNamespace(
            state=SimpleNamespace(agent=agent, caller=CallerContext.sovereign()),
            json=AsyncMock(return_value={"mode": "isolated"}),
        )
        registry = proxy.agent.features["ChannelFeature"].registry
        assert started == polls == [proxy._client]
        assert registry.get("email") is not None

        PollingEmailClient.fail_next_start = True
        changed = await set_privacy_mode(request)
        assert changed["success"] and changed["mode"] == "isolated"
        assert changed["email_restart_failures"] == [proxy.name]
        assert proxy._client is None
        assert proxy._terminal_lifecycle_latched
        assert getattr(proxy, "enabled", True)  # Same default as the disable endpoint.
        assert registry.get("email") is None

        disabled = await disable_feature(request, proxy.name)
        assert disabled["status"] == "disabled"
        assert agent.features[proxy.name] is proxy  # HTTP disable is a soft toggle.
        assert not proxy.enabled
        assert proxy._client is None and registry.get("email") is None

        retried = await set_privacy_mode(request)
        assert retried["success"] and retried["mode"] == "isolated"
        assert {
            "child_started": proxy._client is not None or len(started) != 1,
            "bridge_republished": registry.get("email") is not None,
            "polling_resumed": len(polls) != 1,
        } == {"child_started": False, "bridge_republished": False, "polling_resumed": False}
        assert not retried.get("email_restart_failures")
        assert "retry" not in retried["message"].lower()


@pytest.fixture
def email_privacy_lifecycle(cursor_email_channel, native_tool_effect_agent, monkeypatch):
    from types import SimpleNamespace

    from kestrel_sovereign.auth import CallerContext

    @asynccontextmanager
    async def start(*, initial="normal"):
        attempts = []

        class TrackedEmailClient(CursorEmailClient):
            fail_next_start = False

            async def start(self):
                attempts.append(self)
                if type(self).fail_next_start:
                    type(self).fail_next_start = False
                    raise RuntimeError("synthetic email relaunch failed")
                await super().start()

        async with cursor_email_channel(
            receive_only=True, privacy=initial, client_type=TrackedEmailClient,
        ) as (proxy, _, _):
            agent = await native_tool_effect_agent(did="did:test:email-privacy-lifecycle")
            agent.features[proxy.name] = proxy
            from kestrel_sovereign.privacy import PrivacyMode

            agent._privacy_mode = PrivacyMode(initial)
            agent.storage.set_privacy_mode(agent._privacy_mode)
            agent.privacy_agent.set_mode(agent._privacy_mode)
            monkeypatch.delattr(proxy.agent, "privacy_config")
            monkeypatch.setattr(
                type(proxy.agent), "privacy_config",
                property(lambda _: get_privacy_preset(agent.privacy_mode.value)), raising=False,
            )

            def request(mode):
                return SimpleNamespace(
                    state=SimpleNamespace(agent=agent, caller=CallerContext.sovereign()),
                    json=AsyncMock(return_value={"mode": mode}),
                )

            def fail_next_start():
                TrackedEmailClient.fail_next_start = True

            yield proxy, request, attempts, fail_next_start

    return start


class _ObservedPrivacyRestartLock(asyncio.Lock):
    def __init__(self):
        super().__init__()
        self.waiter = asyncio.Event()

    async def acquire(self):
        if self.locked():
            self.waiter.set()
        return await super().acquire()


async def test_privacy_retry_skips_disable_while_queued_for_restart_lock(email_privacy_lifecycle, monkeypatch):
    from kestrel_sovereign.endpoints.agent import set_privacy_mode
    from kestrel_sovereign.endpoints.features import disable_feature

    async with email_privacy_lifecycle() as (proxy, request, attempts, fail_next_start):
        fail_next_start()
        changed = await set_privacy_mode(request("isolated"))
        assert changed["email_restart_failures"] == [proxy.name]
        assert proxy._client is None and proxy._terminal_lifecycle_latched
        assert len(attempts) == 2

        lock = _ObservedPrivacyRestartLock()
        monkeypatch.setattr(proxy, "_email_privacy_restart_lock", lock)
        async with lock:
            retried = asyncio.create_task(set_privacy_mode(request("isolated")))
            await asyncio.wait_for(lock.waiter.wait(), 3)
            # The background task selected this feature and is now queued at its lock.
            disabled = await disable_feature(request("isolated"), proxy.name)
            assert disabled["status"] == "disabled" and not proxy.enabled
            assert proxy._client is None
            owed_after_disable = proxy._email_privacy_restart_pending
            # An unauthorized retry would expose itself as a restart failure.
            fail_next_start()
        result = await asyncio.wait_for(retried, 3)
        assert result["success"] and result["mode"] == "isolated"
        assert not result.get("email_restart_failures")
        assert "retry" not in result["message"].lower()
        assert owed_after_disable is None
        assert len(attempts) == 2
        assert proxy._client is None and proxy._authoritative_inbound_channel_type() is None


async def test_privacy_offer_mismatch_skips_a_feature_disabling_with_a_live_child(
    email_privacy_lifecycle, monkeypatch,
):
    from kestrel_sovereign.endpoints.agent import set_privacy_mode
    from kestrel_sovereign.endpoints.features import disable_feature

    async with email_privacy_lifecycle() as (proxy, request, attempts, _):
        first = proxy._client
        lock = _ObservedPrivacyRestartLock()
        monkeypatch.setattr(proxy, "_email_privacy_restart_lock", lock)
        disabling = asyncio.Event()
        finish_disable = asyncio.Event()
        on_disable = proxy.on_disable

        async def paused_disable():
            disabling.set()
            await finish_disable.wait()
            await on_disable()

        monkeypatch.setattr(proxy, "on_disable", paused_disable)
        async with lock:
            changing = asyncio.create_task(set_privacy_mode(request("isolated")))
            await asyncio.wait_for(lock.waiter.wait(), 3)
            disable = asyncio.create_task(disable_feature(request("isolated"), proxy.name))
            await asyncio.wait_for(disabling.wait(), 3)
            assert proxy._client is first
        try:
            result = await asyncio.wait_for(changing, 3)
            assert result["success"] and not result.get("email_restart_failures")
            assert attempts == [first]
        finally:
            finish_disable.set()
            assert (await asyncio.wait_for(disable, 3))["status"] == "disabled"


@pytest.mark.parametrize("enabled_mode,failed_mode", [("normal", "isolated"), ("isolated", "normal")])
async def test_enable_uses_current_privacy_after_disabling_a_failed_email_restart(
    email_privacy_lifecycle, enabled_mode, failed_mode,
):
    from kestrel_sovereign.endpoints.agent import set_privacy_mode
    from kestrel_sovereign.endpoints.features import disable_feature, enable_feature

    async with email_privacy_lifecycle(initial=enabled_mode) as (proxy, request, attempts, fail_next_start):
        fail_next_start()
        failed = await set_privacy_mode(request(failed_mode))
        assert failed["mode"] == failed_mode and failed["email_restart_failures"] == [proxy.name]
        assert (await disable_feature(request(failed_mode), proxy.name))["status"] == "disabled"
        owed_after_disable = proxy._email_privacy_restart_pending

        changed = await set_privacy_mode(request(enabled_mode))
        assert changed["success"] and changed["mode"] == enabled_mode
        assert len(attempts) == 2 and proxy._client is None
        assert proxy._authoritative_inbound_channel_type() is None and not changed.get("email_restart_failures")
        assert owed_after_disable is None

        assert (await enable_feature(request(enabled_mode), proxy.name))["status"] == "enabled"
        assert len(attempts) == 3 and proxy._client is attempts[-1]
        assert proxy._authoritative_inbound_channel_type() == "email"
        assert ("_kestrel_host_runtime_capabilities" in proxy._client.kwargs["config"]) is (enabled_mode == "normal")


async def test_privacy_confirmation_returns_its_snapshot_during_a_later_transition(
    cursor_email_channel, native_tool_effect_agent, monkeypatch
):
    from types import SimpleNamespace

    from kestrel_sovereign.endpoints import agent as endpoint
    from kestrel_sovereign.privacy import PrivacyMode

    async with cursor_email_channel(receive_only=True) as (proxy, _, _):
        agent = await native_tool_effect_agent(did="did:test:email-confirmation-snapshot")
        agent.features[proxy.name] = proxy
        entered = asyncio.Event()
        unblock = asyncio.Event()

        async def renegotiate():
            if not entered.is_set():
                entered.set()
                await unblock.wait()

        monkeypatch.setattr(proxy, "renegotiate_email_cursor_privacy", renegotiate)
        monkeypatch.setattr(endpoint, "get_agent", lambda _request: agent)
        agent._pending_privacy_transition = PrivacyMode.ISOLATED
        confirmation = asyncio.create_task(endpoint.confirm_privacy_mode(SimpleNamespace()))
        try:
            await asyncio.wait_for(entered.wait(), 3)
            second = await asyncio.wait_for(agent.set_privacy_mode_with_effects(PrivacyMode.NORMAL), 3)
            if second.requires_confirmation:
                second = await asyncio.wait_for(agent.confirm_privacy_transition(), 3)
            assert second.applied
            assert agent.privacy_mode is PrivacyMode.NORMAL
        finally:
            unblock.set()
            result = await confirmation
        assert result["success"] and result["applied"]
        assert result["mode"] == "isolated"
        assert not result["allows_cloud_llm"]
        assert "isolated" in result["message"].lower()


async def test_email_replay_repairs_missing_history_from_original_event(
    cursor_email_channel, monkeypatch,
):
    async with cursor_email_channel(receive_only=True) as (proxy, backend, dispatcher):
        channel = proxy.agent.features["ChannelFeature"]
        turn = AsyncMock()
        proxy.agent.process_input = turn
        key = "email:history-interrupted"
        with monkeypatch.context() as crash:
            crash.setattr(channel, "_log_message", AsyncMock())
            client = proxy._client
            client.lost_ack = True
            await client.emit(key)
            await _settle_email_ingress(proxy)
        [original] = await dispatcher.list_durable_deliveries()
        assert original.status == "acknowledged"
        assert not await backend.fetch_all("SELECT id FROM channel_messages")

        await proxy.shutdown()
        await proxy.initialize()
        replacement = proxy._client
        replay = {**replacement.message(key), "content": "Changed replay content"}
        monkeypatch.setattr(replacement, "message", lambda _key: replay)
        await backend.execute(
            "CREATE TRIGGER fail_history BEFORE INSERT ON channel_messages "
            "BEGIN SELECT RAISE(ABORT, 'synthetic history failure'); END"
        )
        await replacement.emit(key)
        await _settle_email_ingress(proxy)
        assert not replacement.ack_attempts
        assert replacement.retry_attempts == [key]
        await backend.execute("DROP TRIGGER fail_history")
        for _ in range(2):
            await replacement.emit(key)
            await _settle_email_ingress(proxy)

        assert replacement.checkpointed == [key, key]
        assert len(await dispatcher.list_durable_deliveries()) == 1
        turn.assert_awaited_once()
        rows = await backend.fetch_all(
            "SELECT id, content, metadata FROM channel_messages"
        )
        assert len(rows) == 1
        [(row_id, content, metadata)] = rows
        assert row_id == original.event.source_event_id
        assert channel._decrypt_content(content, json.loads(metadata) if metadata else None) == (
            "Synthetic inbox notice"
        )


@pytest.mark.parametrize("first_has_cursor", [True, False], ids=["fallback", "legacy-to-cursor"])
async def test_email_replay_across_distribution_negotiation_runs_one_turn(
    cursor_email_channel, tmp_path, first_has_cursor, caplog,
):
    key = "email:negotiation-replay"
    async with cursor_email_channel(receive_only=True, declares_ack=first_has_cursor) as (
        proxy, backend, dispatcher,
    ):
        handled = asyncio.Event()
        notice = AsyncMock(side_effect=lambda *_args, **_kwargs: handled.set())
        proxy.agent.process_input = notice
        first = proxy._client
        if first_has_cursor:
            first.lost_ack = True
            await first.emit(key)
        else:
            await first.event_handler({"type": "channel.inbound", "payload": first.message(key)})
        await _settle_email_ingress(proxy)
        await asyncio.wait_for(handled.wait(), 2)
        notice.assert_awaited_once()

        metadata = next(tmp_path.glob("child-venv/**/kestrel_channel_email-*.dist-info"))
        declaration = metadata / "entry_points.txt"
        if first_has_cursor:
            declaration.unlink()
        else:
            declaration.write_text(
                "[kestrel.host_runtime_capabilities]\n"
                "channel-inbound-acknowledgement-v1 = kestrel_channel_email.service:main\n"
            )
            assert await backend.fetch_val(
                "SELECT source_event_id FROM durable_signal_events"
            ) == key

        await proxy.shutdown()
        await proxy.initialize()
        replacement = proxy._client
        if first_has_cursor:
            assert "_kestrel_host_runtime_capabilities" not in replacement.kwargs["config"]
            channel = proxy.agent.features["ChannelFeature"]
            channel.registry.route_message = AsyncMock()
            await replacement.event_handler({
                "type": "channel.inbound", "payload": replacement.message(key),
            })
            await _settle_email_ingress(proxy)
        else:
            assert "_kestrel_host_runtime_capabilities" in replacement.kwargs["config"]
            await replacement.emit(key)
            await asyncio.wait_for(
                asyncio.gather(*proxy._event_ingress_tasks, return_exceptions=True), timeout=5,
            )
            assert proxy._terminal_lifecycle_latched

        notice.assert_awaited_once()
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        assert not replacement.ack_attempts
        if first_has_cursor:
            channel.registry.route_message.assert_not_awaited()
        else:
            assert replacement.pending == {key}
            assert "cursor remains pending" in caplog.text
            assert await dispatcher.list_durable_deliveries() == []


@pytest.mark.timeout(12)
async def test_email_startup_overflow_retries_after_handlers_are_ready(cursor_email_channel):
    first, overflow = "email:startup-first", "email:startup-overflow"

    class OverflowClient(CursorEmailClient):
        async def emit(self, key, **kwargs):
            await super().emit(key, **kwargs)
            if key == first:
                await super().emit(overflow)

    async with cursor_email_channel(receive_only=True, client_type=OverflowClient) as (proxy, _, dispatcher):
        client = proxy._client
        advertised = client.host_ingress_capabilities
        client.host_ingress_capabilities = None
        client.restart_notice = first
        try:
            await asyncio.wait_for(client.replacement_sent.wait(), 5)
            assert proxy._traffic_gate.closed
            assert client.pending == {first, overflow}
            assert not client.retry_attempts and not client.ack_attempts
            client.host_ingress_capabilities = advertised
        finally:
            client.finish_start.set()
        await _wait_for_email_gate_to_reopen(proxy)
        await _settle_email_ingress(proxy)
        assert client.checkpointed == [first]
        assert client.retry_attempts == [overflow]
        assert client.pending == {overflow}
        assert len(await dispatcher.list_durable_deliveries()) == 1


@pytest.mark.parametrize("confirm", [False, True], ids=["set", "confirm"])
async def test_cancelled_applied_privacy_request_finishes_email_renegotiation(
    cursor_email_channel, native_tool_effect_agent, monkeypatch, confirm,
):
    from kestrel_sovereign.privacy import PrivacyMode

    async with cursor_email_channel(receive_only=True) as (proxy, _, _):
        agent = await native_tool_effect_agent(did="did:test:email-cancelled-privacy")
        agent.features[proxy.name] = proxy
        monkeypatch.setattr(
            type(proxy.agent), "privacy_config",
            property(lambda _: get_privacy_preset(agent.privacy_mode.value)), raising=False,
        )
        original = proxy._client
        async with proxy._traffic_gate.admit():
            if confirm:
                agent._pending_privacy_transition = PrivacyMode.ISOLATED
                request = asyncio.create_task(agent.confirm_privacy_transition())
            else:
                request = asyncio.create_task(agent.set_privacy_mode_with_effects(PrivacyMode.ISOLATED))
            try:
                async with asyncio.timeout(3):
                    while not proxy._traffic_gate.closed:
                        await asyncio.sleep(0.01)
                assert agent.privacy_mode is PrivacyMode.ISOLATED
            finally:
                request.cancel()
                # Let cancellation reach the waiting request while the call
                # is still admitted, then release the call so it can drain.
                await asyncio.sleep(0)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(request, 2)
        async with asyncio.timeout(2):
            while proxy._client is None or proxy._client is original or proxy._traffic_gate.closed:
                await asyncio.sleep(0.01)
        assert "_kestrel_host_runtime_capabilities" not in proxy._client.kwargs["config"]


@pytest.mark.parametrize("privacy", ["ephemeral", "isolated", "deidentified"])
async def test_legacy_email_replay_reads_only_receipt_metadata(cursor_email_channel, monkeypatch, privacy):
    key = "email:metadata-only-replay"
    async with cursor_email_channel(receive_only=True) as (proxy, backend, dispatcher):
        turn = AsyncMock()
        proxy.agent.process_input = turn
        await proxy._client.emit(key)
        await _settle_email_ingress(proxy)
        turn.assert_awaited_once()

        proxy.agent.privacy_config = get_privacy_preset(privacy)
        await proxy.reload()
        decode = Mock(wraps=dispatcher._durable_store._row_to_delivery)
        monkeypatch.setattr(dispatcher._durable_store, "_row_to_delivery", decode)
        client = proxy._client
        await client.event_handler({"type": "channel.inbound", "payload": client.message(key)})
        await _settle_email_ingress(proxy)
        decode.assert_not_called()
        turn.assert_awaited_once()
        assert await backend.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
