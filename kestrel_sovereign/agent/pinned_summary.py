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
prompt is fitted again for the model that serves it, so the reply row says
whether a prompt a provider accepted held it, and it overrides the user row.
It is false for a reused Codex thread, which is sent only the live message. A
reply stored without the key leaves the user row's answer standing.
"""

from __future__ import annotations

import html
from typing import Any, Callable, Dict, List, Optional

from .context_stages import PinnedSummary, assemble_dynamic_user_context, wrap_memories
from .memory_manager import _render_recalled_row
from .token_budget import DEFAULT_ALLOCATION

#: User-turn metadata key naming the summary row pinned for the session.
PINNED_SUMMARY_KEY = "pinned_summary_id"

#: Metadata key saying whether the turn sent it, on the user and the reply row.
PINNED_SUMMARY_SENT_KEY = "pinned_summary_sent"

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


def served_pinned_summary_metadata(context: Any) -> Dict[str, bool]:
    """What a stored reply records about the slot, once a provider accepted a prompt."""
    served = getattr(context, "pinned_summary_served", None)
    if type(served) is not bool or not pinned_summary_metadata(context):
        return {}
    return {PINNED_SUMMARY_SENT_KEY: served}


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
