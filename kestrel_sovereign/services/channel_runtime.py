"""Dispatch a verified private message to the owner's existing Kestrel runtime."""

from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

from kestrel_sdk.channels import ChannelMessage, MessageDirection
from kestrel_sdk.channels.webhook import IncomingText
from kestrel_sdk.signals import Status
from kestrel_sdk.spending import Expense

from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.signals.sources.channels import (
    build_signal_for_channel_message,
)

from .private_channel import ChannelWork, TurnRefused

if TYPE_CHECKING:
    from kestrel_sovereign.kestrel_agent import KestrelAgent


def _private_turn_inputs(event: IncomingText, prompt: str, addendum: str | None) -> tuple[str, str]:
    """Keep the original user text in history, including literal command prefixes.

    Only the registered template rendered from our host-created, redacted envelope
    belongs in the turn directive. Never interpolate a participant's text into it.
    """
    return event.text, "\n\n".join(part for part in (addendum, prompt) if part)


class _PrivateInvocation:
    """Adapt a channel signal to interactive chat. The agent owns all cognition and memory."""

    def __init__(self, work: ChannelWork, agent: "KestrelAgent", approvals: AbstractContextManager):
        self.approvals = approvals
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
        text, directive = _private_turn_inputs(self.work.turn.event, prompt, system_prompt_addendum)
        with await self.work.dispatch_scope(), self.approvals:
            self.answer = await self.agent.process_input(
                text,
                session_id=session_id,
                invocation_context=invocation,
                invocation_id=invocation_id,
                invocation_provenance=invocation_provenance,
                pre_turn_guard=pre_turn_guard,
                system_prompt_addendum=directive,
                system_prompt_budget_bytes=system_prompt_budget_bytes,
                anchored_doctrine=anchored_doctrine,
            )
        return self.answer


async def generate_private_reply(
    work: ChannelWork, agent: "KestrelAgent", *, channel: str, approvals: AbstractContextManager | None = None
):
    """Use an untrusted channel source and the native agent's journal and process_input."""
    event = work.turn.event
    if (
        not isinstance(event, IncomingText)
        or work.state != "queued"
        or agent.did != work.turn.route.did
        or not event.text.strip()
    ):
        raise TurnRefused("No private text turn")
    invocation = _PrivateInvocation(work, agent, nullcontext() if approvals is None else approvals)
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
    result = await agent.dispatcher.dispatch_private_message(signal, invocation.process_input)
    if result.status != Status.OK or not isinstance(invocation.answer, str) or not invocation.answer.strip():
        raise TurnRefused("Companion turn unavailable")
    await work.generated(invocation.answer)
