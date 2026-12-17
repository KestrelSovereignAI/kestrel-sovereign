"""Run an explicit command through the private dispatcher and native permission hook."""

from uuid import uuid4

import pytest
from kestrel_sovereign.features.security.approval_queue import ChannelListener
from kestrel_sdk.channels import ChannelMessage, MessageDirection
from kestrel_sdk.channels.webhook import IncomingText
from kestrel_sdk.signals import Status

from kestrel_sovereign.features.security import ApprovalQueue, PermissionLevel, PermissionStore, SecurityHook
from kestrel_sovereign.features.webhooks.feature import WebhookFeature
from kestrel_sovereign.hooks.manager import HooksManager
from kestrel_sovereign.signals import OrderedLockManager, SignalDispatcher, SignalLogStore, SourceRegistry
from kestrel_sovereign.signals.sources.channels import build_signal_for_channel_message
from kestrel_sovereign.storage.db import SQLiteBackend
from tests.utils.native_tool_effects import drive_native


@pytest.mark.asyncio
async def test_ask_command_keeps_private_conversation(native_feature_case, tmp_path):
    manager, agent = native_feature_case.manager, native_feature_case.agent
    feature = WebhookFeature(agent)
    await feature.initialize()
    agent.features[feature.name] = feature
    manager.register_provider(feature.name, feature.get_agent_skills(), feature, {"!webhooks list": "webhooks_list"})
    permissions = PermissionStore(str(tmp_path / "perms.db"))
    await permissions.initialize()
    await permissions.register_tool(feature.name, "webhooks_list", PermissionLevel.ASK)
    queue = ApprovalQueue(permission_store=permissions)
    manager.hooks_manager = HooksManager()
    manager.hooks_manager.register(SecurityHook(permissions, queue))
    backend = SQLiteBackend(str(tmp_path / "signals.db"))
    await backend.connect()
    store = SignalLogStore(backend)
    await store.initialize()
    dispatcher = SignalDispatcher(agent=agent, registry=SourceRegistry(), lock_manager=OrderedLockManager(), store=store)
    signal = build_signal_for_channel_message(
        ChannelMessage(channel_type="whatsapp", direction=MessageDirection.INBOUND,
                       sender="participant", recipient="companion", content="private direct message"),
        target_agent=agent.did, session_id=str(uuid4()),
    )
    asked = []

    async def notify(request):
        asked.append(request.tool_name)
        queue.cancel_request(request.id)

    async def execute(prompt, *, session_id, **kwargs):
        from kestrel_sovereign.services.channel_runtime import _private_turn_inputs

        event = IncomingText(message_id="m", peer="owner", timestamp=1, text="!webhooks list")
        text, directive = _private_turn_inputs(event, prompt, "existing policy")
        assert text == event.text and text not in directive
        assert directive.startswith("existing policy") and "[CHANNEL_MESSAGE]" in directive
        with queue.channel_approvals(ChannelListener(notify, 5)):
            assert queue.has_interactive_channel(queue, session_id)
            await drive_native(agent, lambda: manager.execute_command(text))
            return "private answer"

    try:
        result = await dispatcher.dispatch_private_message(signal, execute)
        assert result.status == Status.OK
        assert result.artifact is None
        assert asked == ["webhooks_list"]
    finally:
        await dispatcher.shutdown_durable_delivery()
        await backend.close()
