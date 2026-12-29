"""One prior session's summary, carried through the whole of a new session.

A new session reaches an earlier session's compaction summary only through
memory retrieval, so a follow-up that retrieves nothing ("ok thanks") would
lose it. The first summary a session's own retrieval surfaces is pinned: every
later turn sends it as one message ahead of the history.

Sessions carry no link to the session they continue, so retrieval is what
chooses the summary. The choice is recorded as a row id in the metadata of the
user turn that made it and of each turn after it. That is stored data, so the
pin survives a restart and the session's own compaction, and no existing row
changes. The summary itself is always read from its own row, under the rules
recall applies.

A pinned summary is not always a sent one: a turn keeps its pin when the slot
did not fit. ``pinned_summary_sent`` records which it was. The user row, stored
before the model is called, says whether the turn's plan held the slot. The
prompt is fitted again for each model call, so the assistant row says whether
the calls a provider answered had it, and it overrides the user row: true when
all of them did, false when none did, and ``some_calls`` when they differ, as
when tool output takes its room. It is false for a reused Codex thread, which
is sent only the live message, unless this turn sent it there. The row of a
turn that was stopped or failed says so too. An assistant row without the key
knows nothing beyond the plan: no provider had answered, or the dispatcher
sends the prompt as planned.
"""

from __future__ import annotations

import html
from typing import Any, Callable, Dict, List, Optional, Union

from .context_stages import PinnedSummary, assemble_dynamic_user_context, wrap_memories
from .memory_manager import _render_recalled_row
from .token_budget import DEFAULT_ALLOCATION

#: User-turn metadata key naming the summary row pinned for the session.
PINNED_SUMMARY_KEY = "pinned_summary_id"

#: Metadata key saying whether the turn sent it, on the user and the assistant row.
PINNED_SUMMARY_SENT_KEY = "pinned_summary_sent"

#: Its value on an assistant row when the turn's model calls differ.
SENT_ON_SOME_CALLS = "some_calls"

#: Most of the whole payload budget the slot may take: the standard memories
#: share. The slice itself changes with the conversation's length, and a limit
#: that followed it would move the cut of a long summary as the session grows.
PINNED_SUMMARY_SHARE = DEFAULT_ALLOCATION["memories"]


def holds_pinned_summary(messages: List[Dict[str, Any]]) -> bool:
    return any(isinstance(message, PinnedSummary) for message in messages)


def pinned_summary_metadata(context: Any) -> Dict[str, Any]:
    """What a stored user turn records about the pin of the context planned for it."""
    row_id = getattr(context, "pinned_summary_id", None)
    if type(row_id) is not int:
        return {}
    return {
        PINNED_SUMMARY_KEY: row_id,
        PINNED_SUMMARY_SENT_KEY: holds_pinned_summary(context.messages),
    }


def record_model_call(
    context: Any, messages: List[Dict[str, Any]], *,
    route: Optional[str] = None, sent: bool = True,
) -> None:
    """Note whether the model had the slot on one call of the turn.

    ``sent`` is false when the adapter did not send the prompt's slot. A
    resumed thread is sent only what is new, and it still holds the slot if an
    earlier call of this turn sent it on the same ``route``.
    """
    calls = context.pinned_summary_calls
    calls.append((route, holds_pinned_summary(messages) and (sent or (route, True) in calls)))


def unprepared_call_recorder(context: Any) -> Dict[str, Callable[[List[Dict[str, Any]]], None]]:
    """The tool loop's ``note_call`` option for a turn that fits no prompt per attempt.

    The loop then fits its own, and can drop a slot that the turn's first call
    was sent as planned.
    """
    if not pinned_summary_metadata(context).get(PINNED_SUMMARY_SENT_KEY):
        return {}

    def note_call(messages: List[Dict[str, Any]]) -> None:
        if not context.pinned_summary_calls:
            record_model_call(context, context.messages)
        record_model_call(context, messages)

    return {"note_call": note_call}


def served_pinned_summary_metadata(context: Any) -> Dict[str, Union[bool, str]]:
    """What an assistant row records about the slot, once the turn made a call it knows of."""
    if not pinned_summary_metadata(context) or not context.pinned_summary_calls:
        return {}
    had_it = {had for _, had in context.pinned_summary_calls}
    return {PINNED_SUMMARY_SENT_KEY: SENT_ON_SOME_CALLS if len(had_it) > 1 else had_it.pop()}


def render_pinned_summary(
    row: Dict[str, Any], *, max_tokens: int, count_tokens: Callable[[str], int],
) -> Optional[PinnedSummary]:
    """The slot's message, whole when it fits, else cut and marked, else None.

    Only the row decides the bytes: no rank, score or access count appears, so
    the message is the same on every turn and stays in the cached prefix. It
    uses the retrieved-context envelope, which the system prompt declares to be
    data, and the summary is escaped so it cannot close that envelope.
    """
    metadata = row.get("metadata") or {}
    superseded_by = metadata.get("superseded_by")
    label = (
        f"NOTE: superseded by {html.escape(str(superseded_by), quote=False)}.\n"
        if superseded_by else ""
    )

    def message(body: str) -> str:
        return assemble_dynamic_user_context([wrap_memories(body)])

    body = _render_recalled_row(
        row.get("content") or "",
        prefix=(
            "--- PINNED SUMMARY (from an earlier session) ---\n"
            "NOTE: The same summary is kept here for this whole session. "
            f"It was written {str(row.get('created_at') or 'at an unknown time')[:16]}.\n"
            f"{label}\n"
        ),
        suffix="\n--- END PINNED SUMMARY ---",
        escape=True,
        summary=True,
        fits=lambda rendered: count_tokens(message(rendered)) <= max_tokens,
    )
    if body is None:
        return None
    pinned = PinnedSummary(role="user", content=message(body))
    pinned.row_id = row["id"]
    return pinned
