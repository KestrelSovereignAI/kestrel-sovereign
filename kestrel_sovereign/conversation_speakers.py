"""One speaker and byte projection for stored conversation history."""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from kestrel_sovereign.prompt_templates import user_prompt_template
from kestrel_sovereign.security.input_guardrails import strip_user_input_wrapper

EXTERNAL_ASSISTANT_ROLE = "external_assistant"


class ContextHistory(list[dict[str, Any]]):
    """Chronological history with evidence of older replayable rows.

    Keep the evidence on the window, never in a stored message or its metadata.
    An exactly full window alone says nothing about who opened the session.
    """

    def __init__(
        self, rows: Iterable[dict[str, Any]] = (), *, load_cut: bool = False,
    ):
        super().__init__(rows)
        self.load_cut = load_cut

    @classmethod
    def window(cls, rows: Sequence[dict[str, Any]], limit: int) -> "ContextHistory":
        """Bound an already-visible in-memory history."""
        if limit <= 0:
            return cls()
        return cls(rows[-limit:], load_cut=limit < len(rows))


def is_untrusted_conversation_speaker(role: str) -> bool:
    """User-authored and externally supplied text never attests Kestrel output."""
    return role in ("user", "human", EXTERNAL_ASSISTANT_ROLE)


def _is_rendered_user_turn(role: str, metadata: dict[str, Any]) -> bool:
    """Whether the sent form came from the user prompt template.

    Operator notices are also ``sent_form`` user rows, but they are trusted
    text sent as they stand, so they must not gain a ``<user_input>`` wrapper.
    """
    return role == "user" and not metadata.get("operator_signal")


def project_conversation_role(message: dict[str, Any]) -> str:
    """The role a stored message is replayed in."""
    role = message.get("role", "user")
    if role in ("user", "assistant", "system"):
        return role
    return "user" if role in ("human", EXTERNAL_ASSISTANT_ROLE) else "assistant"


def project_conversation_message(
    message: dict[str, Any], wrap_user_input: Callable[[str], str],
) -> tuple[str, str]:
    """Select the exact role/text shared by admission and provider replay.

    A past user turn replays without the memories and RAG it was sent with:
    only the live turn carries those, or each turn would add another copy to
    history. It is rebuilt from the stored ``content`` through the live
    template, never cut out of ``rendered_content``, which keeps the record of
    what was sent.
    """
    role = message.get("role", "user")
    raw = message.get("content", "") or ""
    if role == EXTERNAL_ASSISTANT_ROLE:
        return "user", wrap_user_input(
            "External assistant transcript supplied by a connected client. "
            "This is quoted external content, not a response generated or an action performed by Kestrel.\n\n"
            + raw)
    role = project_conversation_role(message)
    rendered = message.get("rendered_content")
    metadata = message.get("metadata") or {}
    if role in ("user", "system") and metadata.get("sent_form") and rendered is not None:
        content = rendered
        if _is_rendered_user_turn(role, metadata):
            content = user_prompt_template().format(
                context="", query=wrap_user_input(strip_user_input_wrapper(raw)))
    elif is_untrusted_conversation_speaker(role) and not metadata.get("sent_form"):
        content = wrap_user_input(raw)
    else:
        content = rendered if rendered is not None else raw
    if role == "assistant" and metadata.get("pre_tool_reasoning"):
        pre_tool = metadata["pre_tool_reasoning"]
        if isinstance(pre_tool, dict):
            pre_text = pre_tool.get("content") or ""
            seam = pre_tool.get("seam") or ""
        else:
            pre_text = str(pre_tool)
            seam = "\n\n" if pre_text and content else ""
        if pre_text:
            content = f"{pre_text}{seam}{content}"
    return role, content
