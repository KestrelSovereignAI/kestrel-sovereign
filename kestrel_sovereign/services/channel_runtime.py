"""Dispatch a verified private message to the owner's existing Kestrel runtime."""

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from kestrel_sdk.channels import ChannelMessage, MessageDirection
from kestrel_sdk.channels.webhook import IncomingText
from kestrel_sdk.signals import Status
from kestrel_sdk.spending import Expense

from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.signals import (
    SourceRegistry,
)
from kestrel_sovereign.signals.sources.channels import (
    build_channel_message_registration,
    build_signal_for_channel_message,
)

from .private_channel import ChannelWork, TurnRefused

if TYPE_CHECKING:
    from kestrel_sovereign.kestrel_agent import KestrelAgent


class _PrivateInvocation:
    """Adapt a channel signal to interactive chat. The agent owns all cognition and memory."""

    def __init__(self, work: ChannelWork, agent: "KestrelAgent"):
        self.work, self.agent = work, agent
        self.did = agent.did
        self.answer = None

    async def process_input(
        self,
        prompt: str,
        *,
        session_id: str,
        invocation_id=None,
        invocation_provenance=None,
        pre_turn_guard=None,
        system_prompt_addendum=None,
        system_prompt_budget_bytes=None,
        anchored_doctrine=None,
    ):
        route = self.work.turn.route
        if session_id != str(route.conversation_id) or self.agent.did != route.did:
            raise TurnRefused("Conversation authority changed")
        invocation = LLMInvocationContext(
            session_id=session_id, companion_id=route.companion, user_id=route.owner, redact_content=True
        )
        from kestrel_sovereign.hold import require_turn_start_allowed

        await require_turn_start_allowed(self.agent)
        await self.work.claim(Expense.MODEL)
        # A verified owner message is an interactive turn, not a background wake.
        # Do not return prose to the signal log or replace the agent's provider.
        self.answer = await self.agent.process_input(
            self.work.turn.event.text,
            session_id=session_id,
            invocation_context=invocation,
            invocation_id=invocation_id,
            invocation_provenance=invocation_provenance,
            pre_turn_guard=pre_turn_guard,
            system_prompt_addendum=system_prompt_addendum,
            system_prompt_budget_bytes=system_prompt_budget_bytes,
            anchored_doctrine=anchored_doctrine,
        )


async def generate_private_reply(work: ChannelWork, agent: "KestrelAgent", *, channel: str):
    """Use an untrusted channel source and the native agent's journal and process_input."""
    event = work.turn.event
    if (
        not isinstance(event, IncomingText)
        or work.state != "queued"
        or agent.did != work.turn.route.did
        or not event.text.strip()
    ):
        raise TurnRefused("No private text turn")
    invocation = _PrivateInvocation(work, agent)
    registry = SourceRegistry()
    source = build_channel_message_registration()
    registry.register(
        replace(
            source,
            prompt_template=Path(__file__).resolve().parents[1]
            / "prompts"
            / "signals"
            / "private_channel_message.md",
            log_redaction=replace(source.log_redaction, summarize=lambda _: "private direct message"),
        )
    )
    dispatcher = agent.dispatcher.scoped_cognition(registry, invocation.process_input)
    signal = build_signal_for_channel_message(
        ChannelMessage(
            channel_type=channel,
            direction=MessageDirection.INBOUND,
            sender="participant",
            recipient="companion",
            # Never copy a private message into the durable signal ledger. The
            # encrypted inbox already owns the input until native chat accepts it.
            content="private direct message",
        ),
        target_agent=agent.did,
        session_id=str(work.turn.route.conversation_id),
    )
    try:
        result = await dispatcher.dispatch_signal(signal)
        if (
            result.status != Status.OK
            or not isinstance(invocation.answer, str)
            or not invocation.answer.strip()
        ):
            raise TurnRefused("Companion turn unavailable")
        await work.generated(invocation.answer)
    finally:
        await dispatcher.shutdown_durable_delivery()
