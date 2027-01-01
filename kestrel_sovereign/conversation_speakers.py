"""One speaker and byte projection for stored conversation history."""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from kestrel_sovereign.prompt_templates import user_prompt_template
from kestrel_sovereign.security.input_guardrails import (
    HISTORY_META_CLOSE,
    HISTORY_META_OPEN,
    strip_user_input_wrapper,
)

EXTERNAL_ASSISTANT_ROLE = "external_assistant"

#: How a history message's send time is spelled for the model: the stored
#: minute, in UTC, the precision recalled memories are shown with.
SENT_AT_FORMAT = "%Y-%m-%d %H:%M UTC"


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


def message_sent_at(message: dict[str, Any]) -> str | None:
    """When a stored history message was sent, spelled for the model.

    ``None`` for a row that carries no time: only the session-local buffers of
    the volatile privacy modes keep rows without one. A time that is there but
    cannot be read is refused: ``created_at`` is never stored that way.

    The row's own stored time, never one taken from the current turn, so the
    row renders the same bytes on every turn that replays it, and after a
    restart. Whole minutes in UTC, as recalled memories are shown.
    """
    created_at = message.get("created_at")
    if created_at is None:
        return None
    # Imported here: ``kestrel_sovereign.storage`` imports this module while
    # it initializes (``ContextHistory``), so a module-level import would make
    # a cycle for every importer that reaches this module first.
    from kestrel_sovereign.storage.conversation_created_at import parse_stored_timestamp

    parsed = parse_stored_timestamp(created_at)
    if parsed is None:
        raise ValueError(
            f"history row {message.get('id')!r} has a created_at that is not a time")
    return parsed.strftime(SENT_AT_FORMAT)


def history_message_labels(message: dict[str, Any], role: str) -> tuple[str, ...]:
    """What Kestrel says about one replayed history message, in order.

    Every note shown beside a history message is decided here, so each is
    counted in the history budget and the lumpy anchor alike, and renders the
    same bytes on every turn.

    A message replayed in the user's role is labelled with when it was sent.
    Kestrel's own replies are not: each follows the user message that opened
    its exchange, and a model shown its earlier replies each opening with a
    time tends to open the next one with one as well. System rows are not:
    a summary's row was written when the session was compacted, not when
    anything in it was said.
    """
    sent_at = message_sent_at(message) if role == "user" else None
    return (f"sent {sent_at}",) if sent_at is not None else ()


def label_history_message(labels: Sequence[str], text: str) -> str:
    """``text`` behind one line that carries its ``labels``; ``text`` alone when there are none.

    The line is outside the ``<user_input>`` wrapper and before it, so
    neither the model nor ``extract_raw_user_content`` can read it as words
    the person wrote. The system prompt names the tag
    (``ANTI_INJECTION_SYSTEM_PROMPT``).
    """
    if not labels:
        return text
    return f"{HISTORY_META_OPEN}{'; '.join(labels)}{HISTORY_META_CLOSE}\n{text}"


def project_conversation_message(
    message: dict[str, Any], wrap_user_input: Callable[[str], str],
) -> tuple[str, str]:
    """Select the exact role/text shared by admission and provider replay.

    A past user turn replays without the memories and RAG it was sent with:
    only the live turn carries those, or each turn would add another copy to
    history. It is rebuilt from the stored ``content`` through the live
    template, never cut out of ``rendered_content``, which keeps the record of
    what was sent. What Kestrel says about the message goes in front of it
    (:func:`history_message_labels`); the stored columns never change.
    """
    role, content = _project_body(message, wrap_user_input)
    return role, label_history_message(history_message_labels(message, role), content)


def _project_body(
    message: dict[str, Any], wrap_user_input: Callable[[str], str],
) -> tuple[str, str]:
    """The role a stored message replays in, and its text without any label."""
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
