"""Drive cursor receipts against a real dispatcher and a disposable ledger."""

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from kestrel_sdk.signals import CausationFrame

from kestrel_sovereign.features.channels.feature import ChannelFeature, InboundAdmissionDisposition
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
def receipt_rig(tmp_path, provider, monkeypatch):
    @asynccontextmanager
    async def start(privacy=None, *, pre_upgrade=False):
        from unittest.mock import AsyncMock

        from kestrel_sovereign.signals.durable import DurableSignalStore

        path = tmp_path / "receipts.db"
        with monkeypatch.context() as bootstrap:
            if pre_upgrade:
                bootstrap.setattr(
                    DurableSignalStore, "_initialize_legacy_email_upgrade", AsyncMock(), raising=False,
                )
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


@pytest.mark.parametrize("operation", ["privacy-switch", "email-health", "abandon-as-email"])
async def test_failed_historical_telegram_email_prefix_collision(
    receipt_rig, native_tool_effect_agent, operation,
):
    from unittest.mock import AsyncMock

    from fastapi import HTTPException

    from kestrel_sovereign.auth import CallerContext
    from kestrel_sovereign.endpoints.agent import set_privacy_mode
    from kestrel_sovereign.features.health.checks import check_operator_signal_audit_log
    from kestrel_sovereign.signals.sources.channels import DURABLE_COGNITION_CONSUMER_ID, email_cursor_event_ids

    async with receipt_rig() as rig:
        scoped_key, _ = email_cursor_event_ids(
            rig.agent.did, ("kestrel-channel-email", "MailboxA"), PRIVATE_KEY,
        )
        historical = build_signal_for_channel_message(
            ChannelMessage.from_dict(wire("telegram", scoped_key)),
            rig.agent.did, durable_cognition=True,
        )
        handle = await rig.dispatcher.enqueue_durable_cognition(
            historical, source_event_id=scoped_key, consumer_id=DURABLE_COGNITION_CONSUMER_ID,
        )
        await handle.wait()
        assert (await handle.wait_for_durable_admission()).acknowledged
        [delivery] = await rig.dispatcher.list_durable_deliveries()
        assert delivery.event.source_event_id == scoped_key
        assert delivery.event.dedupe_key == f"telegram:{scoped_key}"
        await rig.db.execute(
            "UPDATE durable_signal_deliveries SET status = 'failed' WHERE event_id = ?",
            (delivery.event.event_id,),
        )

        if operation == "email-health":
            report = await check_operator_signal_audit_log(rig.agent, settlements_only=True)
            assert "failed_email_delivery_count" not in report.get("details", {})
            assert delivery.event.event_id not in str(report)
            return

        agent = await native_tool_effect_agent(did="did:test:telegram-email-prefix-collision")
        agent.dispatcher = rig.dispatcher
        payload = {"mode": "isolated"}
        if operation == "abandon-as-email":
            payload["abandon_failed_email_event"] = delivery.event.event_id
        request = SimpleNamespace(
            state=SimpleNamespace(agent=agent, caller=CallerContext.sovereign()),
            app=SimpleNamespace(state=SimpleNamespace(agent_manager=None)),
            json=AsyncMock(return_value=payload),
        )
        if operation == "privacy-switch":
            result = await set_privacy_mode(request)
            assert result["success"] and result["mode"] == "isolated"
        else:
            with pytest.raises(HTTPException) as refused:
                await set_privacy_mode(request)
            assert refused.value.status_code == 404
        assert await rig.db.fetch_val("SELECT status FROM durable_signal_deliveries") == "failed"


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


RECEIPT_TRANSITIONS = [
    pytest.param(replay, key_change, legacy, settled,
                 id=f"{replay}-{key_change}-"
                    f"{'legacy' if legacy else 'scoped'}-{'settled' if settled else 'pending'}")
    for replay in ("normal", "ephemeral", "isolated")
    for legacy in (False, True)
    for key_change in ("stable-key", "disable-key", "enable-key", "enable-after-v1")
    if key_change != "enable-after-v1" or not legacy
    for settled in (False, True)
    # An unsettled delivery can't cross a completed privacy switch.
    if replay == "normal" or settled
]


@pytest.mark.parametrize("replay_mode,key_change,legacy,settled", RECEIPT_TRANSITIONS)
async def test_email_receipt_transition_matrix(
    receipt_rig, monkeypatch, replay_mode, key_change, legacy, settled
):
    """A NORMAL notice has one owner across key changes, restart and privacy."""
    if key_change.startswith("enable"):
        monkeypatch.delenv("KESTREL_DATA_KEY", raising=False)
    async with receipt_rig("normal") as rig:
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
                current_ids = feature.email_cursor_event_ids
                if key_change == "enable-after-v1":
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
                        while await rig.db.fetch_val(
                            "SELECT status FROM durable_signal_deliveries"
                        ) != "acknowledged":
                            await asyncio.sleep(0.01)

            rig.agent.privacy_config = get_privacy_preset(replay_mode)
            if key_change.startswith("enable"):
                monkeypatch.setenv("KESTREL_DATA_KEY", "synthetic-data-key-enabled-during-replay")
            elif key_change == "disable-key":
                monkeypatch.delenv("KESTREL_DATA_KEY", raising=False)
            replay = asyncio.create_task(rig.bind("MailboxA")._route_validated_inbound(
                message, cursor_owned_protocol=True,
            ))
            done, _ = await asyncio.wait({replay}, timeout=0.15)
            pending_at_replay = not done
        finally:
            finish.set()
            await asyncio.wait_for(original, 5)
        result = await asyncio.wait_for(replay, 5)
        assert await rig.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        assert len(calls) == 1
        assert pending_at_replay is (not settled and not legacy)
        assert result.durably_admitted is not legacy
        if legacy:
            if replay_mode == "normal":
                assert result.unbound_legacy
            else:
                assert result.disposition is InboundAdmissionDisposition.RETRYABLE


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
    async with receipt_rig("normal") as rig:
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
        if cursor:
            async with asyncio.timeout(5):
                while not await rig.db.fetch_val("SELECT last_error FROM durable_signal_deliveries"):
                    await asyncio.sleep(0.01)
        deliveries = await rig.db.fetch_all("SELECT last_error FROM durable_signal_deliveries")
        assert audit and (deliveries or not cursor)
        assert PRIVATE_CONTENT not in repr((audit, deliveries))


async def test_anonymous_pre_upgrade_email_settles_without_comparing_payload(receipt_rig):
    message = wire("email")
    async with receipt_rig("anonymous", pre_upgrade=True) as rig:
        outcome = await rig.dispatcher.dispatch_signal(
            build_signal_for_channel_message(ChannelMessage.from_dict(message), rig.agent.did),
            source_event_id=message["id"],
        )
        [row] = await rig.db.fetch_all("SELECT payload FROM durable_signal_events")
        assert message["sender"] not in row[0]
        assert outcome.status.value == "ok"

    async with receipt_rig("normal") as upgraded:
        result = await upgraded.bind("MailboxA")._route_validated_inbound(
            message, cursor_owned_protocol=True,
        )
        assert result.durably_admitted
        assert await upgraded.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        assert await upgraded.db.fetch_all(
            "SELECT disposition FROM durable_signal_email_legacy_settlements"
        ) == [("verified_legacy_settlement",)]


@pytest.mark.parametrize("initial,target", [("normal", "isolated"), ("isolated", "normal")])
async def test_privacy_switch_refuses_unsettled_email_delivery(
    receipt_rig, native_tool_effect_agent, initial, target
):
    from kestrel_sovereign.privacy import PrivacyMode

    async with receipt_rig("normal") as rig:
        agent = await native_tool_effect_agent(did="did:test:email-switch")
        agent._privacy_mode = PrivacyMode(initial)
        agent.storage.set_privacy_mode(PrivacyMode(initial))
        agent.privacy_agent.set_mode(PrivacyMode(initial))
        agent.dispatcher = rig.dispatcher
        started = asyncio.Event()
        release = asyncio.Event()

        async def process(_prompt):
            started.set()
            await release.wait()

        rig.agent.process_input = process
        route = asyncio.create_task(rig.bind("MailboxA")._route_validated_inbound(
            wire("email"), cursor_owned_protocol=True,
        ))
        try:
            await asyncio.wait_for(started.wait(), 5)
            result = await agent.set_privacy_mode_with_effects(PrivacyMode(target))
            if result.requires_confirmation:
                result = await agent.confirm_privacy_transition()
            assert result.retryable_conflict
            assert agent._privacy_mode is PrivacyMode(initial)
        finally:
            release.set()
            await asyncio.wait_for(route, 5)
        async with asyncio.timeout(5):
            while await rig.db.fetch_val("SELECT status FROM durable_signal_deliveries") != "acknowledged":
                await asyncio.sleep(0.01)
        result = await agent.set_privacy_mode_with_effects(PrivacyMode(target))
        if result.requires_confirmation:
            result = await agent.confirm_privacy_transition()
        assert result.applied
        assert agent._privacy_mode is PrivacyMode(target)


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
    owners = {
        owner.__name__: owner
        for owner in (DurableSignalStore, PostgresBackend, SignalDispatcher, SignalLogStore)
    }
    projectors.add((PostgresBackend.__name__, "abandon_initial_reservation"))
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


@pytest.mark.parametrize("channel,privacy", [
    ("email", "normal"), ("telegram", "normal"), ("telegram", "ephemeral"),
])
async def test_control_terminal_channel_error_persists_metadata_only(receipt_rig, channel, privacy):
    from kestrel_sovereign.signals.sources.channels import (
        DURABLE_COGNITION_CONSUMER_ID, email_cursor_event_ids,
    )

    async with receipt_rig(privacy) as rig:
        message = ChannelMessage.from_dict(wire(channel))
        signal = build_signal_for_channel_message(message, rig.agent.did, durable_cognition=True)
        source_event_id = message.id
        if channel == "email":
            source_event_id, _ = email_cursor_event_ids(
                rig.agent.did, ("kestrel-channel-email", "MailboxA"), message.id,
            )
            signal.dedupe_key = source_event_id
        store = rig.dispatcher._durable_store
        await store.persist_signal(
            signal, agent_id=rig.agent.did, source_event_id=source_event_id, retention_days=1,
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


@pytest.mark.parametrize("cognition_ran", [False, True], ids=["before-cognition", "after-cognition"])
async def test_legacy_crash_receives_one_unverified_settlement_and_warning(receipt_rig, monkeypatch, cognition_ran):
    """Either crash history advances without turning an unknown outcome into cognition."""
    from kestrel_sovereign.features.health.checks import (
        check_operator_signal_audit_log, check_signal_audit_log,
    )

    message = wire("email")
    calls = []

    async def process(prompt):
        calls.append(prompt)
        return "handled"

    async with receipt_rig("normal", pre_upgrade=True) as rig:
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
        mailbox = restarted.bind("MailboxA")
        replays = await asyncio.gather(*(
            mailbox._route_validated_inbound(message, cursor_owned_protocol=True)
            for _ in range(2)
        ))
        assert all(replay.durably_admitted for replay in replays)
        assert await restarted.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        assert await restarted.db.fetch_val("SELECT count(*) FROM durable_signal_deliveries") == 0
        assert await restarted.db.fetch_val("SELECT count(*) FROM signal_log WHERE id = ?", (original.id,)) == 0
        assert await restarted.db.fetch_all(
            "SELECT disposition, mailbox, legacy_event_id FROM durable_signal_email_legacy_settlements"
        ) == [("unverified_legacy_settlement", "MailboxA", original.id)]
        check = await check_signal_audit_log(restarted.agent)
        assert check["status"] == "warn"
        assert "unverified legacy settlement" in check["message"].lower()
        assert "inbox" in check["message"].lower()
        assert check["details"] == {"unverified_legacy_settlement_count": 1}
        operator_check = await check_operator_signal_audit_log(restarted.agent, settlements_only=True)
        warnings = operator_check["details"]["unverified_legacy_settlements"]
        assert warnings == [{"mailbox": "MailboxA", "message_reference": original.id}]
        assert PRIVATE_CONTENT not in repr(operator_check)
        assert message["sender"] not in repr(operator_check)
        assert message["id"] not in repr(operator_check)
        assert len(calls) == int(cognition_ran)

        # The settlement acts as a receipt even after the old event is purged.
        await restarted.db.execute("DELETE FROM durable_signal_events WHERE event_id = ?", (original.id,))

    async with receipt_rig("normal") as restarted:
        restarted.agent.process_input = process
        replay = await restarted.bind("MailboxA")._route_validated_inbound(
            message, cursor_owned_protocol=True,
        )
        assert replay.durably_admitted
        assert await restarted.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 0
        assert await restarted.db.fetch_val(
            "SELECT count(*) FROM durable_signal_email_legacy_settlements"
        ) == 1
        assert len(calls) == int(cognition_ran)


@pytest.mark.parametrize("proof", [
    "ok", "coalesced", "dropped_rate_limit", "dropped_quiet_hours",
    "dropped_cycle", "dropped_validation", "failed", "wrong-agent", "wrong-source", "wrong-id",
])
async def test_completed_legacy_replay_should_receive_receipt_without_readmission(receipt_rig, proof):
    """A completed legacy notice can exit the pause without a second cognition."""
    from kestrel_sovereign.features.health.checks import check_signal_audit_log

    message = wire("email")
    calls = []

    async def process(prompt):
        calls.append(prompt)
        return "handled"

    async with receipt_rig("normal", pre_upgrade=True) as rig:
        rig.agent.process_input = process
        original = build_signal_for_channel_message(ChannelMessage.from_dict(message), rig.agent.did)
        handle = await rig.dispatcher.enqueue_signal(original, source_event_id=message["id"])
        assert (await handle.wait()).status.value == "ok"
        assert await rig.db.fetch_one(
            "SELECT id, target_agent, source, status FROM signal_log WHERE id = ?", (original.id,)
        ) == (original.id, rig.agent.did, "channel.message", "ok")
        assert await rig.db.fetch_val("SELECT count(*) FROM durable_signal_deliveries") == 0
        if proof == "wrong-agent":
            await rig.db.execute("UPDATE signal_log SET target_agent = ?", ("did:test:another-agent",))
        elif proof == "wrong-source":
            await rig.db.execute("UPDATE signal_log SET source = ?", ("another.source",))
        elif proof == "wrong-id":
            await rig.db.execute("UPDATE signal_log SET id = ?", ("sig_another_event",))
        elif proof != "ok":
            await rig.db.execute("UPDATE signal_log SET status = ?", (proof,))

    async with receipt_rig("normal") as restarted:
        restarted.agent.process_input = process
        replay = await restarted.bind("MailboxA")._route_validated_inbound(
            message, cursor_owned_protocol=True,
        )
        assert await restarted.db.fetch_val("SELECT count(*) FROM durable_signal_events") == 1
        assert len(calls) == 1
        assert replay.durably_admitted, "the completed legacy notice still leaves the producer paused"
        assert await restarted.db.fetch_all(
            "SELECT disposition, mailbox, legacy_event_id FROM durable_signal_email_legacy_settlements"
        ) == [(
            "verified_legacy_settlement" if proof == "ok" else "unverified_legacy_settlement",
            "MailboxA", original.id,
        )]
        assert (await check_signal_audit_log(restarted.agent))["status"] == ("pass" if proof == "ok" else "warn")


async def test_post_upgrade_email_without_delivery_stays_unbound_after_restart(receipt_rig):
    pre_upgrade = wire("email", "historical@example.test")
    post_upgrade = wire("email", "recent@example.test")

    async def persist_without_cognition(rig, message):
        signal = build_signal_for_channel_message(ChannelMessage.from_dict(message), rig.agent.did)
        receipt = await rig.dispatcher._durable_store.persist_signal(
            signal, agent_id=rig.agent.did, source_event_id=message["id"], retention_days=1,
        )
        return receipt.event_id

    async with receipt_rig("normal", pre_upgrade=True) as rig:
        historical_id = await persist_without_cognition(rig, pre_upgrade)
    async with receipt_rig("normal") as upgraded:
        recent_id = await persist_without_cognition(upgraded, post_upgrade)

    async with receipt_rig("normal") as restarted:
        mailbox = restarted.bind("MailboxA")
        refused = await mailbox._route_validated_inbound(post_upgrade, cursor_owned_protocol=True)
        assert refused.unbound_legacy
        settled = await mailbox._route_validated_inbound(pre_upgrade, cursor_owned_protocol=True)
        assert settled.durably_admitted
        assert await restarted.db.fetch_all(
            "SELECT legacy_event_id FROM durable_signal_email_legacy_settlements"
        ) == [(historical_id,)]
        assert await restarted.db.fetch_val(
            "SELECT count(*) FROM durable_signal_deliveries WHERE event_id = ?", (recent_id,)
        ) == 0
