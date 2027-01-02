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
        async with asyncio.timeout(5):
            while await rig.db.fetch_val(
                "SELECT count(*) FROM durable_signal_deliveries WHERE status = 'acknowledged'"
            ) != 2:
                await asyncio.sleep(0.005)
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
        email_cursor_event_ids,
    )

    async with receipt_rig() as rig:
        scoped_key, _ = email_cursor_event_ids(
            rig.agent.did, ("kestrel-channel-email", "MailboxA"), PRIVATE_KEY,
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
        assert "Legacy channel notice has no verified producer binding" in caplog.text
        assert await rig.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 1


RECEIPT_TRANSITIONS = [
    pytest.param(first, replay, key_change, legacy, settled,
                 id=f"{first}-{replay}-{key_change}-"
                    f"{'legacy' if legacy else 'scoped'}-{'settled' if settled else 'pending'}")
    for first in ("normal", "ephemeral", "isolated")
    for replay in ("normal", "ephemeral", "isolated")
    for legacy in (False, True)
    for key_change in ("stable-key", "disable-key", "enable-key", "enable-after-v1")
    # A keyless volatile host cannot create its original integrity proof.
    if key_change in {"stable-key", "disable-key"} or (
        first == "normal" and (key_change == "enable-key" or not legacy)
    )
    for settled in (False, True)
]


@pytest.mark.parametrize("first_mode,replay_mode,key_change,legacy,settled", RECEIPT_TRANSITIONS)
async def test_email_receipt_transition_matrix(
    receipt_rig, monkeypatch, first_mode, replay_mode, key_change, legacy, settled
):
    """Replay consults one immutable notice and never runs cognition twice."""
    if key_change.startswith("enable"):
        monkeypatch.delenv("KESTREL_DATA_KEY", raising=False)
    async with receipt_rig(first_mode) as rig:
        calls = []
        started = asyncio.Event()
        finish = asyncio.Event()
        message = wire("email")

        async def process(prompt):
            calls.append(prompt)
            started.set()
            await finish.wait()

        rig.agent.process_input = process
        if legacy:
            original = asyncio.create_task(rig.dispatcher.dispatch_signal(
                build_signal_for_channel_message(ChannelMessage.from_dict(message), rig.agent.did),
                source_event_id=message["id"],
            ))
        else:
            from kestrel_sovereign.features.channels import feature

            with monkeypatch.context() as original_scope:
                current_ids = getattr(feature, "email_cursor_event_ids", None)
                if key_change == "enable-after-v1" and current_ids is not None:
                    def old_keyless_id(*args):
                        _, (keyless,) = current_ids(*args)
                        return keyless, ()

                    original_scope.setattr(feature, "email_cursor_event_ids", old_keyless_id)
                original = asyncio.create_task(rig.bind("MailboxA")._route_validated_inbound(
                    message, cursor_owned_protocol=True,
                ))
                await asyncio.wait_for(started.wait(), 5)
        try:
            await asyncio.wait_for(started.wait(), 5)
            if settled:
                finish.set()
                await asyncio.wait_for(original, 5)
                if not legacy:
                    async with asyncio.timeout(5):
                        while await rig.db.fetch_val("SELECT status FROM durable_signal_deliveries") != "acknowledged":
                            await asyncio.sleep(0.005)

            rig.agent.privacy_config = get_privacy_preset(replay_mode)
            if key_change.startswith("enable"):
                monkeypatch.setenv("KESTREL_DATA_KEY", "synthetic-data-key-enabled-during-replay")
            elif key_change == "disable-key":
                monkeypatch.delenv("KESTREL_DATA_KEY", raising=False)
            replay = asyncio.create_task(rig.bind("MailboxA")._route_validated_inbound(
                message, cursor_owned_protocol=True,
            ))
            done, _ = await asyncio.wait({replay}, timeout=0.4)
            pending_at_replay = not done
        finally:
            finish.set()
            await asyncio.wait_for(original, 5)
        result = await asyncio.wait_for(replay, 5)
        async with asyncio.timeout(5):
            while await rig.db.fetch_val(
                "SELECT count(*) FROM durable_signal_deliveries WHERE status IN ('pending', 'leased', 'initial_reserved')"
            ):
                await asyncio.sleep(0.005)
        assert await rig.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        assert len(calls) == 1
        assert not pending_at_replay, "receipt lookup waited for a running turn"
        assert result.durably_admitted is (settled and not legacy)
        if legacy:
            assert result.unbound_legacy
        elif first_mode != "normal":
            assert await rig.db.fetch_val("SELECT count(*) FROM channel_messages") == 0


PRIVACY_PATHS = (
    [("email", False), ("telegram", True)] if os.environ.get("KESTREL_4891_PROBE_LEGACY")
    else [("email", True)]
)


@pytest.mark.parametrize("channel_type,cursor", PRIVACY_PATHS)
async def test_history_commit_serializes_with_privacy_transition(
    receipt_rig, monkeypatch, channel_type, cursor
):
    from kestrel_sovereign.storage.privacy_wrapper import _resolve_durable_persistence_gate

    async with receipt_rig("normal") as rig:
        history_db = rig.agent.storage.db
        execute = history_db.execute
        at_write = asyncio.Event()
        allow_commit = asyncio.Event()
        transition_started = asyncio.Event()
        commit_modes = []

        async def hold_history_write(sql, *args, **kwargs):
            if "INSERT INTO channel_messages" in sql:
                at_write.set()
                await allow_commit.wait()
                commit_modes.append(rig.agent.privacy_config.storage)
            return await execute(sql, *args, **kwargs)

        async def switch():
            transition_started.set()
            async with _resolve_durable_persistence_gate(rig.agent).exclusive():
                rig.agent.privacy_config = get_privacy_preset("ephemeral")

        monkeypatch.setattr(history_db, "execute", hold_history_write)
        route = asyncio.create_task(rig.bind("MailboxA", channel_type)._route_validated_inbound(
            wire(channel_type), cursor_owned_protocol=cursor,
        ))
        await asyncio.wait_for(at_write.wait(), 5)
        transition = asyncio.create_task(switch())
        await asyncio.wait_for(transition_started.wait(), 5)
        allow_commit.set()
        await asyncio.wait_for(asyncio.gather(route, transition), 5)
        assert commit_modes == ["full"]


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


def test_content_bearing_signal_error_writers_use_one_projection():
    """Require projection at free-form writers and review new ledger writers."""
    import ast
    import inspect
    import textwrap

    from kestrel_sovereign.signals.dispatcher import SignalDispatcher
    from kestrel_sovereign.signals.durable import DurableSignalStore
    from kestrel_sovereign.signals.store import SignalLogStore
    from kestrel_sovereign.storage.db.postgres import PostgresBackend

    metadata_writers = {
        "deactivate_consumer", "claim_delivery", "claim_delivery_for_event",
        "claim_initial_delivery", "release_initial_reservations",
        "recover_abandoned_initial_reservations", "recover_abandoned_leases",
        "recover_owned_pending_cognition_admissions", "begin_cognition_execution",
        "release_delivery_for_hold", "_recover_expired_leases",
    }
    native_entries = {"abandon_initial_reservation", "fail_cognition_delivery"}
    projectors = set()
    native_writes = set()

    for owner in (DurableSignalStore, PostgresBackend, SignalDispatcher):
        cls = ast.parse(textwrap.dedent(inspect.getsource(owner))).body[0]
        for method in cls.body:
            if not isinstance(method, ast.AsyncFunctionDef):
                continue
            for call in ast.walk(method):
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                    continue
                if call.func.attr in native_entries and ast.unparse(call.func.value) in {"backend", "self._backend"}:
                    projectors.add((owner.__name__, method.name))
                if call.func.attr not in {"execute", "fetch_one", "fetch_val"} or not call.args:
                    continue
                sql = ast.unparse(call.args[0])
                if "UPDATE" not in sql or "last_error" not in sql:
                    continue
                if method.name in metadata_writers:
                    bindings = {node.id for arg in call.args[1:] for node in ast.walk(arg)
                                if isinstance(node, ast.Name)}
                    assert not bindings & {"error", "last_error", "reason"}, method.name
                elif owner is PostgresBackend:
                    native_writes.add(method.name)
                else:
                    projectors.add((owner.__name__, method.name))

    assert native_writes == native_entries
    owners = {owner.__name__: owner for owner in (DurableSignalStore, SignalDispatcher, SignalLogStore)}
    projectors.add((SignalLogStore.__name__, "_prepare_outcome"))
    for owner, method in sorted(projectors):
        writer = getattr(owners[owner], method)
        tree = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(writer))))
        assert any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "persisted_signal_error"
            for node in ast.walk(tree)
        ), writer.__qualname__


@pytest.mark.parametrize("privacy", ["normal", "ephemeral"])
async def test_control_terminal_channel_error_persists_metadata_only(receipt_rig, privacy):
    from kestrel_sovereign.signals.sources.channels import DURABLE_COGNITION_CONSUMER_ID

    async with receipt_rig(privacy) as rig:
        message = ChannelMessage.from_dict(wire("telegram"))
        signal = build_signal_for_channel_message(message, rig.agent.did, durable_cognition=True)
        store = rig.dispatcher._durable_store
        await store.persist_signal(
            signal, agent_id=rig.agent.did, source_event_id=message.id, retention_days=1,
        )
        delivery = await store.claim_delivery_for_event(
            agent_id=rig.agent.did, consumer_id=DURABLE_COGNITION_CONSUMER_ID,
            event_id=signal.id, executor_id=rig.dispatcher._durable_delivery_owner,
        )
        assert delivery is not None
        error = RuntimeError(PRIVATE_CONTENT)
        await rig.dispatcher._apply_cognition_control_terminal(delivery, error)
        assert str(error) == PRIVATE_CONTENT
        reason = await rig.db.fetch_val("SELECT last_error FROM durable_signal_deliveries")
        assert reason.startswith("execution_control_unresolved")
        assert PRIVATE_CONTENT not in reason


async def test_anonymous_legacy_identity_refuses_payload_mismatch(receipt_rig, caplog):
    async with receipt_rig("anonymous") as rig:
        message = wire("email")
        await rig.dispatcher.dispatch_signal(
            build_signal_for_channel_message(ChannelMessage.from_dict(message), rig.agent.did),
            source_event_id=message["id"],
        )
        [row] = await rig.db.fetch_all("SELECT payload FROM durable_signal_events")
        assert message["sender"] not in row[0]
        rig.agent.privacy_config = get_privacy_preset("normal")
        result = await rig.bind("MailboxA")._route_validated_inbound(
            message, cursor_owned_protocol=True,
        )
        assert result.unbound_legacy
        assert "cursor remains pending" in caplog.text
        assert await rig.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 1


@pytest.mark.parametrize("cognition_ran", [False, True], ids=["before-cognition", "after-cognition"])
async def test_legacy_crash_leaves_same_receipt_evidence(receipt_rig, monkeypatch, cognition_ran):
    """At the event/outcome write boundary, two histories leave the same receipt evidence."""
    message = wire("email")
    calls = []

    async def process(prompt):
        calls.append(prompt)
        return "handled"

    async with receipt_rig("normal") as rig:
        rig.agent.process_input = process
        original = build_signal_for_channel_message(ChannelMessage.from_dict(message), rig.agent.did)
        route = rig.dispatcher._route_after_durable_persistence

        async def interrupt_before_outcome(*args, **kwargs):
            if cognition_ran:
                await route(*args, **kwargs)
            raise asyncio.CancelledError

        with monkeypatch.context() as patch:
            patch.setattr(rig.dispatcher, "_route_after_durable_persistence", interrupt_before_outcome)
            handle = await rig.dispatcher.enqueue_signal(original, source_event_id=message["id"])
            with pytest.raises(asyncio.CancelledError):
                await handle.wait()

        assert len(calls) == int(cognition_ran)
        assert await rig.db.fetch_val(
            "SELECT count(*) FROM durable_signal_events WHERE source_event_id = ?", (message["id"],)
        ) == 1
        assert await rig.db.fetch_val("SELECT count(*) FROM durable_signal_deliveries") == 0
        assert await rig.db.fetch_val("SELECT count(*) FROM signal_log WHERE id = ?", (original.id,)) == 0

    async with receipt_rig("normal") as restarted:
        restarted.agent.process_input = process
        replay = await restarted.bind("MailboxA")._route_validated_inbound(
            message, cursor_owned_protocol=True,
        )
        assert replay.unbound_legacy
        assert await restarted.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        assert await restarted.db.fetch_val("SELECT count(*) FROM durable_signal_deliveries") == 0
        assert await restarted.db.fetch_val("SELECT count(*) FROM signal_log WHERE id = ?", (original.id,)) == 0
        assert len(calls) == int(cognition_ran)


@pytest.mark.xfail(strict=True, reason="Meridian has not ruled on legacy receipt settlement proof")
async def test_completed_legacy_replay_should_receive_receipt_without_readmission(receipt_rig):
    """A completed legacy notice can exit the pause without a second cognition."""
    message = wire("email")
    calls = []

    async def process(prompt):
        calls.append(prompt)
        return "handled"

    async with receipt_rig("normal") as rig:
        rig.agent.process_input = process
        original = build_signal_for_channel_message(ChannelMessage.from_dict(message), rig.agent.did)
        handle = await rig.dispatcher.enqueue_signal(original, source_event_id=message["id"])
        assert (await handle.wait()).status.value == "ok"
        assert await rig.db.fetch_val("SELECT status FROM signal_log WHERE id = ?", (original.id,)) == "ok"
        assert await rig.db.fetch_val("SELECT count(*) FROM durable_signal_deliveries") == 0

    async with receipt_rig("normal") as restarted:
        restarted.agent.process_input = process
        replay = await restarted.bind("MailboxA")._route_validated_inbound(
            message, cursor_owned_protocol=True,
        )
        assert await restarted.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        assert len(calls) == 1
        assert replay.durably_admitted, "the completed legacy notice still leaves the producer paused"
