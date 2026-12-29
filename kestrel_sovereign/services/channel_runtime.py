"""Dispatch a verified private message to the owner's existing Kestrel runtime."""

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kestrel_sdk.channels import ChannelMessage, MessageDirection
from kestrel_sdk.channels.webhook import IncomingText
from kestrel_sdk.signals import Status
from kestrel_sdk.spending import Expense

from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.security.encryption import DecryptionError
from kestrel_sovereign.signals.sources.channels import (
    build_signal_for_channel_message,
)
from kestrel_sovereign.storage.session_id_column import SESSION_ID_KEY
from kestrel_sovereign.storage.turn_provenance import (
    SIGNAL_WAKE_REPLY_KEY,
    WakeReplyReceipt,
)

from .private_channel import ChannelWork, TurnRefused

if TYPE_CHECKING:
    from kestrel_sovereign.kestrel_agent import KestrelAgent
    from kestrel_sovereign.storage.privacy_wrapper import PrivacyEnforcingStorage


@dataclass(frozen=True, slots=True)
class PlainReplyLimit:
    """One plain-text send. Never used for approval prompts or other structured messages."""

    max_characters: int
    notice: str

    def __post_init__(self):
        if type(self.max_characters) is not int or self.max_characters < 1:
            raise ValueError("A positive character limit is required")
        if (
            not isinstance(self.notice, str)
            or not self.notice.strip()
            or len(self.notice) > self.max_characters
        ):
            raise ValueError("A nonempty notice must fit in one reply")

    async def project(
        self,
        answer: str,
        *,
        storage: "PrivacyEnforcingStorage",
        receipt: WakeReplyReceipt,
        session_id: str,
    ) -> str:
        """Only refer someone to the full reply if the exact live row is readable."""
        if len(answer) <= self.max_characters:
            return answer
        row_id = receipt.message_id
        if type(row_id) is not int or row_id < 1:
            raise TurnRefused("Full reply was not persisted")
        try:
            row = await storage.get_conversation_message(row_id)
        except DecryptionError:
            raise TurnRefused("Full reply is unreadable") from None
        meta = row.get("metadata") if isinstance(row, dict) else None
        if (
            not isinstance(meta, dict)
            or row.get("id") != row_id
            or row.get("role") != "assistant"
            or row.get("content") != answer
            or meta.get(SESSION_ID_KEY) != session_id
            or meta.get(SIGNAL_WAKE_REPLY_KEY) != receipt.signal_id
        ):
            raise TurnRefused("Full reply not found in this conversation")
        return self.notice


def _private_turn_inputs(event: IncomingText, prompt: str, addendum: str | None) -> tuple[str, str]:
    """Keep the original user text in history, including literal command prefixes.

    Only the registered template rendered from our host-created, redacted envelope
    belongs in the turn directive. Never interpolate a participant's text into it.
    """
    return event.text, "\n\n".join(part for part in (addendum, prompt) if part)


class _PrivateInvocation:
    """Adapt a channel signal to interactive chat. The agent owns all cognition and memory."""

    def __init__(
        self,
        work: ChannelWork,
        agent: "KestrelAgent",
        approvals: AbstractContextManager,
        receipt: WakeReplyReceipt | None = None,
    ):
        self.receipt = receipt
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
            session_id=session_id,
            companion_id=route.companion,
            user_id=route.owner,
            redact_content=True,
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
                **({"wake_reply": self.receipt} if self.receipt is not None else {}),
            )
        return self.answer


async def generate_private_reply(
    work: ChannelWork,
    agent: "KestrelAgent",
    *,
    channel: str,
    approvals: AbstractContextManager | None = None,
    plain_reply_limit: PlainReplyLimit | None = None,
):
    """Use an untrusted channel source and the native agent's journal and process_input."""
    event = work.turn.event
    if (
        not work.turn.requires_model
        or not isinstance(event, IncomingText)
        or work.state != "queued"
        or agent.did != work.turn.route.did
        or not event.text.strip()
    ):
        raise TurnRefused("No private text turn")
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
    # Keep the private row id off the dispatcher's public completion event.
    # Only the native agent gets this receipt, never the signal callback signature.
    receipt = WakeReplyReceipt(signal.id) if plain_reply_limit is not None else None
    invocation = _PrivateInvocation(work, agent, nullcontext() if approvals is None else approvals, receipt)
    result = await agent.dispatcher.dispatch_private_message(signal, invocation.process_input)
    if result.status != Status.OK or not isinstance(invocation.answer, str) or not invocation.answer.strip():
        raise TurnRefused("Companion turn unavailable")
    answer = invocation.answer
    if plain_reply_limit is not None:
        # Close the turn's model grant before any additional storage await.
        # generated() still owns the same idempotent barrier for every caller.
        await work.finish_dispatch()
        if receipt is None or receipt.signal_id != signal.id:
            raise TurnRefused("Private reply provenance unavailable")
        answer = await plain_reply_limit.project(
            answer,
            storage=agent.storage,
            receipt=receipt,
            session_id=str(work.turn.route.conversation_id),
        )
    await work.generated(answer)
