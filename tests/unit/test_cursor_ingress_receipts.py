"""Drive cursor receipts against a real dispatcher and a disposable ledger."""

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from kestrel_sdk.signals import CausationFrame

from kestrel_sovereign.features.channels.feature import ChannelFeature
from kestrel_sovereign.features.channels.models import ChannelMessage
from kestrel_sovereign.features.isolated_runtime import ProxyFeature
from kestrel_sovereign.privacy import get_privacy_preset
from kestrel_sovereign.signals.sources.channels import build_signal_for_channel_message
from kestrel_sovereign.storage.async_database import AsyncDatabase
from tests.unit.test_durable_signal_delivery import _channel_dispatcher, _close
from tests.unit.test_isolated_feature_runtime import _cfg_runtime

PRIVATE_KEY = "message@private-mailbox.example"
PRIVATE_CONTENT = "confidential notice body"


@pytest.fixture
def provider():
    # Run the same defenses through Telegram on the pre-email baseline.
    return "telegram" if os.environ.get("KESTREL_4891_PROBE_TELEGRAM") else "email"


@pytest.fixture
def receipt_rig(tmp_path, provider):
    @asynccontextmanager
    async def start(privacy=None):
        path = tmp_path / "receipts.db"
        db, agent, dispatcher = await _channel_dispatcher(path, "did:test:cursor-receipts")
        agent.storage = SimpleNamespace(agent_id=agent.did, db=AsyncDatabase(db))
        agent.storage_path = str(path)
        agent.signal_registry = dispatcher._registry
        agent.dispatcher = dispatcher
        if privacy:
            agent.privacy_config = get_privacy_preset(privacy)
        channel = ChannelFeature(agent)
        agent.features = {"ChannelFeature": channel}
        await channel.initialize()

        def bind(name, channel_type=provider):
            proxy = ProxyFeature(
                agent,
                replace(_cfg_runtime(), class_name=name, distribution=f"kestrel-channel-{channel_type}"),
            )
            proxy._host_config = {"allowed_senders": ["555"]} if channel_type == "telegram" else {}
            proxy._client = SimpleNamespace(capabilities={
                "channel": {"channel_type": channel_type, "send_tool": f"{channel_type}_send"}
            })
            proxy._refresh_channel_bridge()
            return proxy

        try:
            yield SimpleNamespace(db=db, dispatcher=dispatcher, agent=agent, bind=bind)
        finally:
            await dispatcher.shutdown_durable_delivery()
            await _close(db, agent)

    return start


def wire(provider, key=PRIVATE_KEY, *, recipient="mailbox@example.test"):
    return {
        "id": key, "direction": "inbound", "channel_type": provider,
        "sender": "555" if provider == "telegram" else "sender@private-domain.example",
        "recipient": recipient, "content": PRIVATE_CONTENT,
        "metadata": {"dedupe_key": key},
    }


@pytest.mark.parametrize("privacy", ["ephemeral", "isolated", "deidentified"])
@pytest.mark.parametrize("field", ["preview", "key"])
async def test_private_cursor_receipt_retains_no_sender_content_or_raw_key(
    receipt_rig, provider, privacy, field
):
    async with receipt_rig(privacy) as rig:
        message = wire(provider)
        assert (await rig.bind("MailboxA")._route_validated_inbound(
            message, cursor_owned_protocol=True,
        )).durably_admitted
        if field == "preview":
            rows = await rig.db.fetch_all("SELECT payload_redacted FROM signal_log")
            assert rows
            assert all(f"sender={message['sender']}" not in row[0] for row in rows)
            assert all(PRIVATE_CONTENT not in row[0] for row in rows)
        else:
            [row] = await rig.db.fetch_all("SELECT source_event_id, dedupe_key FROM durable_signal_events")
            assert PRIVATE_KEY not in repr(row)
            logs = await rig.db.fetch_all("SELECT dedupe_key FROM signal_log")
            assert PRIVATE_KEY not in repr(logs)


@pytest.mark.parametrize("drop", ["validation", "cycle"])
async def test_cursor_receipt_requires_persistence_for_pre_admission_drops(
    receipt_rig, provider, monkeypatch, drop
):
    from kestrel_sovereign.features.channels import feature

    def build(*args, **kwargs):
        signal = build_signal_for_channel_message(*args, **kwargs)
        if drop == "validation":
            signal.payload.pop("content")
        else:
            signal.causation_chain.append(CausationFrame(
                agent_id=signal.target_agent, source=signal.source, signal_id="ancestor",
                turn_id=None, depth=1, emitted_at=datetime.now(timezone.utc),
            ))
        return signal

    monkeypatch.setattr(feature, "build_signal_for_channel_message", build)
    async with receipt_rig() as rig:
        result = await rig.bind("MailboxA")._route_validated_inbound(
            wire(provider), cursor_owned_protocol=True,
        )
        assert await rig.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 0
        assert not result.durably_admitted


@pytest.mark.parametrize("other_binding", ["same-channel", "telegram"])
async def test_cursor_receipt_cannot_be_reused_across_producer_bindings(
    receipt_rig, provider, other_binding
):
    async with receipt_rig() as rig:
        first = rig.bind("MailboxA", "telegram" if other_binding == "telegram" else provider)
        expected_type = "telegram" if other_binding == "telegram" else provider
        assert (await first._route_validated_inbound(
            wire(expected_type), cursor_owned_protocol=True,
        )).durably_admitted
        second = rig.bind("MailboxB")
        message = wire(provider)
        assert (await second._route_validated_inbound(message, cursor_owned_protocol=True)).durably_admitted
        assert (await second._route_validated_inbound(message, cursor_owned_protocol=True)).durably_admitted
        assert len(await rig.dispatcher.list_durable_deliveries()) == 2
        assert await rig.db.fetch_val("SELECT count(*) FROM channel_messages") == 2


async def test_telegram_cannot_claim_email_receipt_by_echoing_its_scoped_key(receipt_rig):
    async with receipt_rig() as rig:
        assert (await rig.bind("MailboxA", "email")._route_validated_inbound(
            wire("email"), cursor_owned_protocol=True,
        )).durably_admitted
        [email_delivery] = await rig.dispatcher.list_durable_deliveries()
        forged_key = " " + email_delivery.event.source_event_id
        result = await rig.bind("Telegram", "telegram")._route_validated_inbound(
            wire("telegram", forged_key), cursor_owned_protocol=True,
        )
        assert not result.durably_admitted
        assert len(await rig.dispatcher.list_durable_deliveries()) == 1


async def test_email_rejects_historical_raw_key_collision_without_binding_proof(receipt_rig):
    from kestrel_sovereign.signals.sources.channels import (
        DURABLE_COGNITION_CONSUMER_ID,
        email_cursor_event_id,
    )

    async with receipt_rig() as rig:
        scoped_key = email_cursor_event_id(
            rig.agent.did, ("kestrel-channel-email", "MailboxA"), PRIVATE_KEY, require_key=False,
        )
        # Model a cursor producer that was allowed to use arbitrary raw
        # source IDs before Core reserved the email namespace.
        legacy = build_signal_for_channel_message(
            ChannelMessage.from_dict(wire("telegram", scoped_key)),
            rig.agent.did, durable_cognition=True,
        )
        handle = await rig.dispatcher.enqueue_durable_cognition(
            legacy, source_event_id=scoped_key, consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        )
        await handle.wait()
        assert (await handle.wait_for_durable_admission()).acknowledged

        email = await rig.bind("MailboxA", "email")._route_validated_inbound(
            wire("email"), cursor_owned_protocol=True,
        )
        assert not email.durably_admitted
        [delivery] = await rig.dispatcher.list_durable_deliveries()
        assert delivery.event.payload["channel_type"] == "telegram"


async def test_pending_unscoped_telegram_delivery_replays_exactly_once(receipt_rig):
    key = "telegram:v2:bot:42:update:103"
    async with receipt_rig() as rig:
        message = wire("telegram", key)
        signal = build_signal_for_channel_message(
            ChannelMessage.from_dict(message), rig.agent.did, durable_cognition=True
        )
        original = await rig.dispatcher._durable_store.persist_signal(
            signal, agent_id=rig.agent.did, source_event_id=key, retention_days=14,
            caller_identity_factory=lambda: rig.dispatcher._protect_durable_caller_identity(signal),
        )
        calls = []

        async def process(prompt):
            calls.append(prompt)

        rig.agent.process_input = process
        telegram = rig.bind("Telegram", "telegram")
        for _ in range(2):
            assert (await telegram._route_validated_inbound(
                message, cursor_owned_protocol=True,
            )).durably_admitted
        async def acknowledged():
            while True:
                [delivery] = await rig.dispatcher.list_durable_deliveries()
                if delivery.status == "acknowledged":
                    return delivery
                await asyncio.sleep(0.01)

        delivery = await asyncio.wait_for(acknowledged(), 5)
        assert delivery.event.event_id == original.event_id
        assert delivery.event.source_event_id == key
        assert len(calls) == 1


async def test_private_cursor_replay_uses_original_acknowledged_delivery(receipt_rig, provider):
    async with receipt_rig("ephemeral") as rig:
        message = wire(provider)
        assert (await rig.bind("MailboxA")._route_validated_inbound(
            message, cursor_owned_protocol=True,
        )).durably_admitted
        [original] = await rig.dispatcher.list_durable_deliveries()
        assert original.status == "acknowledged"
        assert (await rig.bind("MailboxA")._route_validated_inbound(
            message, cursor_owned_protocol=True,
        )).durably_admitted
        [replayed] = await rig.dispatcher.list_durable_deliveries()
        assert replayed.event.event_id == original.event.event_id


async def test_email_receipt_waits_for_elided_delivery_after_privacy_changes(receipt_rig, monkeypatch):
    async with receipt_rig("ephemeral") as rig:
        finish = asyncio.Event()
        switched = asyncio.Event()
        enqueue = rig.dispatcher.enqueue_durable_cognition

        async def process(_prompt):
            await finish.wait()

        async def switch_after_admission(*args, **kwargs):
            handle = await enqueue(*args, **kwargs)
            await handle.wait_for_durable_admission()
            rig.agent.privacy_config = None
            switched.set()
            return handle

        rig.agent.process_input = process
        monkeypatch.setattr(rig.dispatcher, "enqueue_durable_cognition", switch_after_admission)
        route = asyncio.create_task(rig.bind("MailboxA", "email")._route_validated_inbound(
            wire("email"), cursor_owned_protocol=True,
        ))
        try:
            await asyncio.wait_for(switched.wait(), 5)
            assert not route.done()
        finally:
            finish.set()
            result = await asyncio.wait_for(route, 5)
        assert result.durably_admitted


async def test_private_legacy_cursor_receipt_is_explicitly_refused(receipt_rig, provider, caplog):
    async with receipt_rig("ephemeral") as rig:
        message = wire(provider)
        await rig.dispatcher.dispatch_signal(
            build_signal_for_channel_message(ChannelMessage.from_dict(message), rig.agent.did),
            source_event_id=message["id"],
        )
        result = await rig.bind("MailboxA")._route_validated_inbound(
            message, cursor_owned_protocol=True,
        )
        assert not result.durably_admitted
        assert result.disposition.value == "unbound_legacy"
        assert "Legacy volatile channel notice has no verified producer binding" in caplog.text
        assert await rig.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 1


PRIVACY_PATHS = (
    [("email", False), ("telegram", True)] if os.environ.get("KESTREL_4891_PROBE_LEGACY")
    else [("email", True)]
)


@pytest.mark.parametrize("channel_type,cursor", PRIVACY_PATHS)
async def test_cognition_errors_cannot_persist_email_prompt(
    receipt_rig, channel_type, cursor
):
    async with receipt_rig("ephemeral") as rig:
        async def fail(prompt):
            assert PRIVATE_CONTENT in prompt
            raise RuntimeError(prompt)

        rig.agent.process_input = fail
        payload = wire(channel_type)
        if cursor:
            await rig.bind("MailboxA", channel_type)._route_validated_inbound(
                payload, cursor_owned_protocol=True,
            )
        else:
            message = ChannelMessage.from_dict(payload)
            await rig.dispatcher.dispatch_signal(
                build_signal_for_channel_message(message, rig.agent.did), source_event_id=message.id,
            )
        audit = await rig.db.fetch_all("SELECT error FROM signal_log")
        deliveries = await rig.db.fetch_all("SELECT last_error FROM durable_signal_deliveries")
        assert audit and (deliveries or not cursor)
        assert PRIVATE_CONTENT not in repr((audit, deliveries))
