"""
Typed section results and the canonical context-build plan.

``ContextManager.build_context_plan`` is the only context orchestrator.
Production commits the plan's declared side effects before rendering it;
status surfaces render the same plan in dry-run mode.  The legacy
``ContextBuilder.measure_context_breakdown`` method is only a compatibility
adapter over that plan (#2523 / #2534).

Design contract (#2523 required invariant): context construction is a
composition of explicit section results followed by one auditable
finalization boundary. Every section reports content/messages, token
cost, item count, provenance, and any required persistence. The
coordinator applies budget/slack policy; the section *definitions* live here.

Deliberately dependency-light: this module uses the standard library and the
standalone conversation-speaker projection so both ``context_manager`` and
``context_builder`` can import it without an import cycle. It never imports either of them back.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from kestrel_sovereign.conversation_speakers import (
    label_history_message, project_conversation_message, project_conversation_role,
)
from kestrel_sovereign.llm.adapter import LLMAdapter
from kestrel_sovereign.security.input_guardrails import wrap_user_input

from .system_prompt_assembler import PromptPreamble

logger = logging.getLogger(__name__)

# Per-message overhead used by the salvage token estimate and the lumpy
# anchor. Mirrors ``context_builder._MESSAGE_OVERHEAD`` /
# ``format_conversation_history``'s internal ``MESSAGE_OVERHEAD`` so the
# stage math stays in lock-step with the LLM call path. Kept local (not
# imported from context_builder) to preserve the leaf-module property.
_MESSAGE_OVERHEAD = 4


# ---------------------------------------------------------------------------
# Canonical section-content vocabulary
# ---------------------------------------------------------------------------
#
# These strings are byte-load-bearing: downstream LLM prompt caches
# (Anthropic position-indexed cache_control, llama.cpp per-slot KV,
# OpenAI prefix cache) hit only when the emitted bytes are stable across
# turns. Do not reflow — see ``project_anthropic_cache_markers``.

#: Wrapper for the retrieved-memory block placed in dynamic user context.
def wrap_memories(text: str) -> str:
    """Wrap a formatted memory block in its ``<memories>`` envelope."""
    return f"<memories>\n{text}\n</memories>"


#: Wrapper for the retrieved-RAG block placed in dynamic user context.
def wrap_documents(text: str) -> str:
    """Wrap a formatted RAG block in its ``<documents>`` envelope."""
    return f"<documents>\n{text}\n</documents>"


#: The empty ``<retrieved_context>`` envelope used to attribute the one shared
#: dynamic wrapper without charging it once per retrieved section.
RETRIEVED_CONTEXT_EMPTY_ENVELOPE = "<retrieved_context>\n\n</retrieved_context>"


def assemble_dynamic_user_context(blocks: List[str]) -> str:
    """Join dynamic blocks into the per-turn ``<retrieved_context>`` block.

    Returns ``""`` when ``blocks`` is empty so callers can drop the block
    straight into a ``format()`` without emitting dangling wrapper tags.
    This is kept OUT of the system prompt by construction so the cacheable
    system prefix stays byte-stable across turns.
    """
    if not blocks:
        return ""
    return "<retrieved_context>\n" + "\n".join(blocks) + "\n</retrieved_context>"


def count_memory_blocks(text: str) -> int:
    """Count ``[Memory`` markers in a formatted memory block."""
    return text.count("[Memory")


def count_rag_chunks(text: str) -> int:
    """Count RAG chunks by ``[Document`` markers, falling back to ``Source:``."""
    return text.count("[Document") or text.count("Source:")


def build_reflection_guidance_block(items: List[str]) -> str:
    """Render the ACTIVE REFLECTION GUIDANCE block from guidance lines.

    Byte-identical to the former in-line constructions.
    """
    return (
        "\n--- ACTIVE REFLECTION GUIDANCE ---\n"
        + "Based on self-reflection, keep these insights in mind:\n"
        + "".join(f"- {item}\n" for item in items)
        + "--- END GUIDANCE ---"
    )


#: Fixed notice appended to the system prompt in EPHEMERAL privacy mode.
EPHEMERAL_NOTICE = (
    "--- EPHEMERAL MODE ACTIVE ---\n"
    "This conversation is not being recorded. "
    "No history or memories are available.\n"
    "--- END NOTICE ---"
)


def truncation_marker(removed: int, row_id: Optional[int]) -> str:
    """Point a shortened history message back to its stored text."""
    ref = f"db id={row_id}" if row_id is not None else "full content in conversation_history"
    return f"\n\n...[truncated — ~{removed:,} tokens removed, {ref}]...\n\n"


@dataclass(frozen=True)
class QuestionEnds:
    """The outer quarters of the latest question, for fitting each attempt.

    A shorter serving window can give up the slot and so have *more* room for
    the question. Retain its ends outside the wire dict, never the missing
    middle. Work on characters before escaping, so neither a code point nor
    a wrapper is split.
    """

    row_id: int
    tokens: int
    length: int
    head: str = field(repr=False)
    tail: str = field(repr=False)
    #: What the whole question is labelled with (``history_message_labels``).
    #: A clip of it is still that message, sent at the same time.
    labels: tuple[str, ...] = ()

    def render(self) -> str:
        removed = self.tokens - int(self.tokens * (len(self.head) + len(self.tail)) / self.length)
        mark = truncation_marker(removed, self.row_id)
        body = wrap_user_input(self.head + mark + self.tail) if self.head else mark
        return label_history_message(self.labels, body)


class ReplayedMessage(dict):
    """A history message as sent, which also knows the stored row it replays.

    ``row_id`` is set only when the message carries the whole row. A row that
    was cut to fit, or a tool result that was cleared, is not held by the
    history, so recall may still show it. ``opens_exchange`` marks a message
    from the user, and ``question_cut`` a reply that only the pinned summary in
    front of it lets in (:func:`settle_opening`). It is a plain dict to every
    consumer and serializes like one.
    """

    row_id: Optional[int] = None
    opens_exchange: bool = False
    question_cut: bool = False
    question_ends: Optional[QuestionEnds] = None


class ClippedQuestion(ReplayedMessage):
    """A rendered replacement for a replayed question, never the live turn."""

    opens_exchange = True


def _linked_tool_step(message: Dict[str, Any]) -> bool:
    """A call, an addressed result, or a structured tool block on the wire."""
    return bool(message.get("tool_calls") or message.get("tool_call_id")
                or LLMAdapter._is_tool_result_turn(message))


def _tool_step(message: Dict[str, Any]) -> bool:
    return message.get("role") == "tool" or _linked_tool_step(message)


def partial_tool_exchange(
    kept: List[Dict[str, Any]], exchange: List[Dict[str, Any]],
) -> bool:
    """A final answer after a tool step needs its complete exchange.

    While tools are still running, the ordinary call/result pairing rule
    applies. Never turn a completed chain into a question and answer pair.
    A historical tool note with no call or result identifier is ordinary
    history. Cutting it does not orphan a call or invalidate a pinned reply.
    """
    if (len(kept) >= len(exchange) or not exchange
            or exchange[-1].get("role") != "assistant" or _tool_step(exchange[-1])
            or not any(map(_linked_tool_step, exchange[:-1]))):
        return False
    logger.info("Latest reply pair fitting declined for tool exchange")
    return True


def fit_latest_reply(
    history: List[Dict[str, Any]], exchange: List[Dict[str, Any]], *,
    after_slot: bool, fits: Callable[[List[Dict[str, Any]]], bool],
) -> List[Dict[str, Any]]:
    """When the newest question went, try its ends and its whole reply.

    Only an ordinary, stored pair is eligible. Never manufacture a question
    from a notice or move a tool result away from the call that produced it.
    Both stages measure each actual candidate, down to the mark alone.
    """
    if partial_tool_exchange(history, exchange):
        return []
    if len(exchange) != 2 or (history[-2:] == exchange
                              and not isinstance(exchange[0], ClippedQuestion)):
        return history
    question, reply = exchange
    ends = getattr(question, "question_ends", None)
    if (ends is None or reply.get("role") != "assistant" or not _answers_every_tool_call([reply])
            or getattr(reply, "row_id", None) is None):
        return history
    if not fits([reply]):
        return []
    while True:
        clip = ClippedQuestion(role="user", content=ends.render())
        clip.question_ends = question.question_ends
        if fits([clip, reply]):
            return [clip, reply]
        if not ends.head:
            # This can be a freshly formatted reply. It may stay behind
            # the slot only if a later pass knows to drop them together.
            detached = [reply]
            settle_opening(detached, cut=True, after_slot=after_slot)
            return detached
        size = len(ends.head) // 2
        ends = replace(ends, head=ends.head[:size], tail=ends.tail[-size:] if size else "")


class PinnedSummary(ReplayedMessage):
    """The pinned summary's message, which leads the history of every turn.

    ``row_id`` is always set: the summary is shown here and nowhere else.
    :func:`prune_around_pinned_summary` says when pruning drops it. ``tokens``
    is what it was charged in the plan's budget, and ``from_history`` the part
    of that the history slice paid.
    """

    tokens: int = 0
    from_history: int = 0


def opens_exchange(row: Dict[str, Any]) -> bool:
    """Whether a stored row is the user's own, not a notice stored in that role."""
    return (row.get("role") in ("user", "human") and not _tool_step(row)
            and not (row.get("metadata") or {}).get("operator_signal"))


def latest_exchange(
    messages: List[Dict[str, Any]], opens: Callable[[Dict[str, Any]], bool],
) -> List[Dict[str, Any]]:
    """The newest message ``opens`` accepts and all that follow it.

    Only the newest message when it accepts none.
    """
    for index in range(len(messages) - 1, -1, -1):
        if opens(messages[index]):
            return messages[index:]
    return messages[-1:]


def _is_from_user(message: Dict[str, Any]) -> bool:
    """Whether a request may open on it. Tool results come in the user's role, and may not."""
    return project_conversation_role(message) == "user" and (
        not LLMAdapter._is_tool_result_turn(message))


def _answers_every_tool_call(messages: List[Dict[str, Any]]) -> bool:
    """Whether each tool call in ``messages`` has its result there, in either wire form."""
    called, answered = set(), set()
    for message in messages:
        called.update(call.get("id") for call in message.get("tool_calls") or ())
        answered.add(message.get("tool_call_id"))
        content = message.get("content")
        for block in content if isinstance(content, list) else ():
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                called.add(block.get("id"))
            answered.add(block.get("tool_use_id"))
    return called <= answered


def settle_opening(
    history: List[Dict[str, Any]], *, cut: bool, after_slot: bool,
) -> List[Dict[str, Any]]:
    """Drop what may not open ``history`` once its older messages are gone, and return it.

    Every stage that cuts a history calls this, with whether it did (``cut``)
    and whether the pinned summary goes right before it (``after_slot``). The
    history then opens on a message from the user. Behind the summary, which is
    a user message, it may open on one reply whose question was cut: the last
    before the next message from the user, with the results of the tools it
    called, if none is missing. Such a reply goes as soon as the summary does:
    enforce this even on routes such as the Claude CLI that serialize the
    history inside one user message. A tool result opens nothing, because the call it
    answers is gone.

    A history that lost nothing opens as it was loaded, for example on the
    session's own summary.
    """
    if not cut and not (history and getattr(history[0], "question_cut", False)):
        return []

    start = next((n for n, message in enumerate(history) if _is_from_user(message)), len(history))
    if after_slot:
        reply = max((n for n in range(start) if history[n].get("role") == "assistant"),
                    default=start)
        if _answers_every_tool_call(history[reply:start]):
            start = reply
    dropped, history[:start] = history[:start], []
    if history and history[0].get("role") == "assistant":
        history[0].question_cut = True
    return dropped


#: Metadata key of the rows a turn stores after it lost messages of a history that
#: was loaded without any from the user.
HISTORY_WITHOUT_USER_DROPPED_KEY = "history_without_user_dropped"


def loaded_without_user(history: List[Dict[str, Any]]) -> int:
    """How many messages a ``history`` was loaded with, if none is from the user, else 0.

    It has no message to open on, so a cut takes all of it, or all but the reply
    behind the pinned summary. A turn stores the user's message before its reply,
    so either that write failed or the load limit left the message out. It is
    told from the history as loaded: a reply whose question a stage cut is an
    ordinary one.
    """
    return 0 if any(map(_is_from_user, history)) else len(history)


def warn_history_without_user_dropped(
    session_id: Optional[str], loaded: int, stage: str,
) -> None:
    logger.warning(
        "%s dropped history of session %s: %d messages were loaded, none of them from the user",
        stage, session_id, loaded)


def dropped_history_metadata(context: Any) -> Dict[str, bool]:
    """What a stored user or assistant row records about such a loss."""
    lost = getattr(context, "lost_history_without_user", False) is True
    return {HISTORY_WITHOUT_USER_DROPPED_KEY: True} if lost else {}


def prune_around_pinned_summary(
    slot: Optional[PinnedSummary],
    exchange: List[Dict[str, Any]],
    prune: Callable[[Optional[PinnedSummary]], Tuple[List[Dict[str, Any]], bool]],
) -> Tuple[Optional[PinnedSummary], List[Dict[str, Any]]]:
    """The one rule on who pays for the pinned summary, for every stage that prunes.

    Older history pays first, then the summary, and never the latest
    ``exchange``. So the summary is dropped when that lets the whole exchange
    be sent. If neither can keep it whole, keep the summary unless giving
    it up saves a whole reply behind a clipped question.

    ``prune`` is the stage's own. It returns the history it sends beside the
    summary, or without one, and whether that payload fits. The rule compares
    the two results, so it holds whatever the stage does to the history. Every
    call must start from the whole history of the turn: one that starts from
    what an earlier call kept cannot give the older messages back.
    """
    def whole(history: List[Dict[str, Any]]) -> bool:
        return (not exchange or not isinstance(exchange[0], ClippedQuestion)) and (
            history[len(history) - len(exchange):] == exchange)

    history, fits = prune(slot)
    if slot is None or (fits and whole(history)):
        return slot, history
    without, _ = prune(None)
    saves_reply = (len(without) == 2 and isinstance(without[0], ClippedQuestion)
                   and history[-1:] != without[-1:])
    if fits and not whole(without) and not saves_reply:
        return slot, history
    return None, without


def is_cleared_tool_result(content: Any) -> bool:
    """Whether ``microcompact_tool_results`` replaced this content by its marker."""
    return isinstance(content, str) and content.startswith('{"cleared":')


# ---------------------------------------------------------------------------
# Typed per-build plan
# ---------------------------------------------------------------------------


class ContextBuildMode(str, Enum):
    """How a context plan will be consumed.

    Planning is read-only in both modes.  ``LIVE`` means the caller will
    subsequently commit the plan's declared side effects before rendering it;
    ``DRY_RUN`` means those requirements are only reported.
    """

    LIVE = "live"
    DRY_RUN = "dry_run"


class SectionStatus(str, Enum):
    """Whether a section was measured and admitted to the model view."""

    INCLUDED = "included"
    EMPTY = "empty"
    EXCLUDED = "excluded"
    SKIPPED = "skipped"
    UNKNOWN = "unknown"
    ERROR = "error"


class SectionDestination(str, Enum):
    """Where a section's produced bytes land in the final assembly."""

    #: Appended to the stable, cacheable system prompt (episodes).
    SYSTEM = "system"
    #: Placed in the per-turn ``<retrieved_context>`` block (memories, RAG).
    DYNAMIC = "dynamic"
    #: Conversation history messages.
    HISTORY = "history"
    #: Provider tool-schema payload, outside chat-message content.
    TOOLS = "tools"


@dataclass
class SectionResult:
    """What a single context section reports back to the coordinator.

    Producers build this (retrieve + format + count) *without* mutating
    the budget; the coordinator's commit step applies budget/slack policy
    and folds the result into :class:`ContextAssembly`. Keeping the two
    apart is what lets the same producer logic be exercised in isolation
    and prevents a content stage from silently owning budget policy.
    """

    name: str
    destination: SectionDestination
    tokens: int = 0
    items: int = 0
    #: For ``SYSTEM`` sections: the text appended after ``"\n\n"``.
    append_text: Optional[str] = None
    #: For ``DYNAMIC`` sections: the already-wrapped block to append.
    dynamic_block: Optional[str] = None
    #: Memory rehearsal-effect targets, recorded only after insertion.
    message_ids: Tuple[int, ...] = ()
    #: ``(row id, session id)`` of the recalled rows that are summaries.
    summary_rows: Tuple[Tuple[int, Optional[str]], ...] = ()
    #: True when the retrieved memories came back as a structured block.
    is_memory_block: bool = False
    #: Populated when retrieval raised; surfaced as a build warning.
    warning: Optional[str] = None
    #: Set by the coordinator when the section's bytes were committed.
    committed: bool = False
    #: Content-free producer observability carried into the context plan.
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextAssembly:
    """Typed per-build state for ``ContextManager.build_context``.

    Exactly one instance is created per ``build_context`` call (a local),
    replacing the loose locals the former 667-line procedure mutated in
    place. Because it is never a shared instance/class attribute,
    concurrent builds cannot cross-contaminate counters or results —
    per-task isolation is a structural property, not a discipline.

    ``dynamic_user_context`` is a *computed* view over ``dynamic_blocks``
    so per-turn retrieved context can never leak into ``system_prompt``:
    the stable system prefix and the volatile user context are separate
    fields by construction.
    """

    system_prompt: str = ""
    prompt_preamble: Optional[PromptPreamble] = None
    dynamic_blocks: List[str] = field(default_factory=list)
    #: A prior session's summary, carried through this whole session.
    pinned_summary: Optional[PinnedSummary] = None
    #: The same message, when the plan gave it up for the latest exchange.
    spare_pinned_summary: Optional[PinnedSummary] = None
    formatted_history: List[Dict[str, str]] = field(default_factory=list)
    #: :func:`loaded_without_user`, and whether the plan then cut that history.
    loaded_without_user: int = 0
    lost_history_without_user: bool = False
    warnings: List[str] = field(default_factory=list)
    episode_count: int = 0
    memory_count: int = 0
    rag_chunks: int = 0
    injected_clauses: Optional[List[str]] = None
    dropped_clauses: Optional[List[str]] = None
    # Before durable salvage, reserve the required wire additions around a
    # fitted question. None means the serving attempt may still prune history.
    extension_prefix: Optional[str] = field(default=None, repr=False)
    live_suffix: str = field(default="", repr=False)

    @property
    def dynamic_user_context(self) -> str:
        """Assemble the per-turn ``<retrieved_context>`` block (or ``""``)."""
        return assemble_dynamic_user_context(self.dynamic_blocks)

    @property
    def messages(self) -> List[Dict[str, str]]:
        """What is sent between the system prompt and the live user message."""
        slot = [] if self.pinned_summary is None else [self.pinned_summary]
        return [*slot, *self.formatted_history]

    @property
    def sent_row_ids(self) -> frozenset[int]:
        """The rows shown outside recall: the pinned one, and history's whole ones."""
        return frozenset(
            message.row_id for message in self.messages
            if isinstance(message, ReplayedMessage) and message.row_id is not None
        )


@dataclass
class ContextSectionPlan:
    """Final, model-visible decision for one section of a context plan.

    ``tokens`` is ``None`` when the caller deliberately chose the cheap
    measurement path.  This distinction is load-bearing: an omitted RAG or
    memory lookup is unknown/skipped, never a measured zero.
    """

    name: str
    destination: SectionDestination
    status: SectionStatus
    tokens: Optional[int]
    budget: Optional[int] = None
    items: Optional[int] = None
    provenance: Tuple[str, ...] = ()
    reason: Optional[str] = None
    raw_tokens: Optional[int] = None
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def included(self) -> bool:
        return self.status is SectionStatus.INCLUDED


@dataclass(frozen=True)
class HistoryPlanSignal:
    """What one turn's plan did with the history it loaded (#4800).

    A reused Codex thread is sent only the live message, but the planner
    still fits the whole loaded history on every turn. These figures say
    whether a fresh thread seeded from that history would hold all of it, and
    against what allocation. ``history_allocation`` is the ceiling the lumpy
    anchor applied (``budget.history``), after the pinned summary took
    ``pinned_summary_from_history`` of it. What recall borrowed of it is
    counted in: the history did not need that part, and the anchor is where
    the whole ceiling puts it (#4802). ``message_count`` is the row count
    the budget was sized for, ``budget_model`` the model it was sized for, and
    ``mandatory_system_tokens`` and ``tools_tokens`` the floor and tool
    reserve it was built with, so a later check can size another count's
    allocation with the same budget (rv-4800-4).

    ``load_cut`` says the load itself left out older rows of the session,
    including any it settled away where the history opens after the cut
    (``settle_opening``). Those are not dropped rows: an ordinary turn reads
    only its newest rows, and ``dropped_rows`` and ``kept_every_row`` speak for
    the rows the plan left out of what the load kept. A turn that seeds a
    thread reset without compaction reads the whole session back to its last
    compaction summary, and a cut there means the fresh thread lacks part of
    it (#4852).
    """

    dropped_rows: int
    history_tokens: int
    history_allocation: int
    pinned_summary_from_history: int
    message_count: int
    mandatory_system_tokens: int
    tools_tokens: int
    budget_model: str
    load_cut: bool = False

    @property
    def kept_every_row(self) -> bool:
        return self.dropped_rows == 0

    @property
    def allocation_before_pin(self) -> int:
        """The history allocation before the pinned summary took its part."""
        return self.history_allocation + self.pinned_summary_from_history

    def with_rows_not_sent(self, count: int) -> "HistoryPlanSignal":
        """This signal, for a prompt that left out ``count`` more of its rows."""
        return replace(self, dropped_rows=self.dropped_rows + count) if count else self


def _stored_row_id(row: Dict[str, Any]) -> Optional[int]:
    value = row.get("id")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def rows_not_sent_whole(loaded: List[Dict[str, Any]], formatted: List[Dict[str, Any]]) -> int:
    """How many of ``loaded`` rows ``formatted`` leaves out or does not send whole.

    ``formatted`` keeps the newest rows, so it lines up with the end of
    ``loaded``. A row counts as sent whole only when it is: a cut opening
    question, or a stored row shortened to fit or over the per-message cap, is
    represented but not whole. A tool result cleared by microcompaction is sent
    that way on any thread.
    """
    missing = max(0, len(loaded) - len(formatted))
    return missing + sum(
        1 for index, (stored, sent) in enumerate(zip(loaded[missing:], formatted))
        if (index == 0 and isinstance(sent, ClippedQuestion)) or (
            getattr(sent, "row_id", None) is None
            and _stored_row_id(stored) is not None
            and not is_cleared_tool_result(stored.get("content"))
        )
    )


def history_plan_signal(
    loaded: List[Dict[str, Any]],
    formatted: List[Dict[str, Any]],
    *,
    load_cut: bool,
    history_tokens: int,
    history_allocation: int,
    pinned_summary_from_history: int,
    message_count: int,
    mandatory_system_tokens: int,
    tools_tokens: int,
    budget_model: str,
) -> HistoryPlanSignal:
    """The signal for a plan that fitted ``loaded`` into ``formatted``.

    ``loaded`` is the history once its opening is settled: a row settled away
    there went with the cut the load made, and ``load_cut`` records it.
    """
    return HistoryPlanSignal(
        dropped_rows=rows_not_sent_whole(loaded, formatted),
        history_tokens=history_tokens,
        history_allocation=history_allocation,
        pinned_summary_from_history=pinned_summary_from_history,
        message_count=message_count,
        mandatory_system_tokens=mandatory_system_tokens,
        tools_tokens=tools_tokens,
        budget_model=budget_model,
        load_cut=load_cut,
    )


@dataclass
class ContextBuildPlan:
    """Read-only description of one production context build.

    The plan owns the exact rendered artifacts, prune decisions, section
    accounting, provenance, warnings, and required writes for a turn.
    ``ContextManager.build_context`` commits ``memory_access_ids`` and
    ``salvage_requirement`` before rendering a live result; diagnostics render
    the same object in :attr:`ContextBuildMode.DRY_RUN` without committing.
    """

    mode: ContextBuildMode
    model: str
    assembly: ContextAssembly
    sections: Dict[str, ContextSectionPlan]
    budget_summary: Dict[str, Any]
    context_limit: int
    response_reserve: int
    total_budget: int
    total_tokens: int
    mandatory_system_tokens: int = 0
    state_of_mind: Any = None
    degraded_mode: bool = False
    degraded_reason: Optional[str] = None
    retryable_route_budget: bool = False
    memory_access_ids: Tuple[int, ...] = ()
    #: The summary row this turn's stored user message records as pinned.
    pinned_summary_id: Optional[int] = None
    salvage_requirement: Optional["PrunedSpan"] = None
    pruned_span: Optional["PrunedSpan"] = None
    durable_salvage_enabled: bool = False
    measurement_complete: bool = True
    microcompacted_tool_results: int = 0
    #: None when the plan did not fit the history itself (a degraded or
    #: ephemeral plan, or a window it could only estimate).
    history_plan: Optional[HistoryPlanSignal] = None

    @property
    def utilization_percent(self) -> float:
        if self.total_budget <= 0:
            return 0.0
        return round(min(100.0, self.total_tokens / self.total_budget * 100.0), 1)

    @property
    def warnings(self) -> List[str]:
        return self.assembly.warnings

    def to_breakdown(self) -> Dict[str, Any]:
        """Render the stable API measurement shape without artifact bodies."""

        rendered: Dict[str, Dict[str, Any]] = {}
        for name, section in self.sections.items():
            row: Dict[str, Any] = {
                "tokens": section.tokens,
                "status": section.status.value,
                "provenance": list(section.provenance),
            }
            if section.budget is not None:
                row["budget"] = section.budget
            if section.items is not None:
                row["count"] = section.items
            if section.raw_tokens is not None:
                row["raw_tokens"] = section.raw_tokens
            if section.reason:
                row["reason"] = section.reason
            row.update(section.details)
            rendered[name] = row

        pruned_span = self.pruned_span
        salvage_requirement = self.salvage_requirement
        unmappable_count = (
            pruned_span.unmappable_count if pruned_span is not None else 0
        )
        if salvage_requirement is not None and unmappable_count:
            salvage_status = "partial_required_not_committed"
        elif salvage_requirement is not None:
            salvage_status = "required_not_committed"
        elif pruned_span is not None and self.durable_salvage_enabled:
            salvage_status = "unavailable_no_persistent_ids"
        elif pruned_span is not None:
            salvage_status = "disabled"
        else:
            salvage_status = "not_required"

        return {
            "model": self.model,
            "context_limit": self.context_limit,
            "response_reserve": self.response_reserve,
            "total_budget": self.total_budget,
            "total_measured": self.total_tokens,
            "utilization_percent": self.utilization_percent,
            "budget_summary": self.budget_summary,
            "sections": rendered,
            "notes": list(self.warnings),
            "measurement_complete": self.measurement_complete,
            "dry_run": self.mode is ContextBuildMode.DRY_RUN,
            "salvage": {
                "feature_enabled": self.durable_salvage_enabled,
                "required": salvage_requirement is not None,
                "status": salvage_status,
                "message_count": (
                    len(salvage_requirement.dropped_ids)
                    if salvage_requirement is not None
                    else 0
                ),
                "pruned_message_count": (
                    pruned_span.total_dropped_count
                    if pruned_span is not None
                    else 0
                ),
                "unmappable_message_count": unmappable_count,
                "token_estimate": (
                    salvage_requirement.token_estimate
                    if salvage_requirement is not None
                    else 0
                ),
                "silent_prune_possible": (
                    pruned_span is not None
                    and (
                        not self.durable_salvage_enabled
                        or unmappable_count > 0
                    )
                ),
            },
            "microcompacted_tool_results": self.microcompacted_tool_results,
        }


# ---------------------------------------------------------------------------
# Canonical section producers
# ---------------------------------------------------------------------------
#
# These turn already-retrieved raw section content into a typed
# :class:`SectionResult`: token cost (on the RAW block — the byte the
# budget gate charges), item count, and the wrapped/append bytes that
# actually land in the assembly. Retrieval remains read-only while the plan is
# built, and normalization after retrieval — count, wrap, gate-input — is
# single-sourced here so the plan's bytes/counts cannot drift (#2523 / #2534).
# The canonical coordinator applies budget policy and records any required
# rehearsal/salvage effects on the plan for the live commit boundary.


def build_memory_section(
    memory_text: str,
    count_tokens: Callable[[str], int],
    *,
    message_ids: Tuple[int, ...] = (),
    summary_rows: Tuple[Tuple[int, Optional[str]], ...] = (),
    is_memory_block: bool = False,
) -> SectionResult:
    """Normalize a retrieved memory block into the shared DYNAMIC section.

    ``tokens`` is the RAW block cost (what both budget gates charge);
    ``dynamic_block`` is the ``<memories>``-wrapped text that lands in the
    per-turn ``<retrieved_context>`` envelope.
    """
    return SectionResult(
        name="memories",
        destination=SectionDestination.DYNAMIC,
        tokens=count_tokens(memory_text),
        items=count_memory_blocks(memory_text),
        dynamic_block=wrap_memories(memory_text),
        message_ids=message_ids,
        summary_rows=summary_rows,
        is_memory_block=is_memory_block,
    )


def build_rag_section(
    rag_context: str,
    count_tokens: Callable[[str], int],
) -> SectionResult:
    """Normalize retrieved RAG context into the shared DYNAMIC section.

    ``tokens`` is the RAW block cost (the budget-gate input);
    ``dynamic_block`` is the ``<documents>``-wrapped text.
    """
    return SectionResult(
        name="rag",
        destination=SectionDestination.DYNAMIC,
        tokens=count_tokens(rag_context),
        items=count_rag_chunks(rag_context),
        dynamic_block=wrap_documents(rag_context),
    )


def build_episode_section(
    episode_context: str,
    episode_count: int,
    count_tokens: Callable[[str], int],
) -> SectionResult:
    """Normalize a formatted episode block into the shared SYSTEM section.

    ``append_text`` is joined onto the stable system prompt with ``"\\n\\n"``
    by the caller; ``items`` is the true ``len(episodes)`` count (never the
    legacy ``"**"`` heuristic).
    """
    return SectionResult(
        name="episodes",
        destination=SectionDestination.SYSTEM,
        tokens=count_tokens(episode_context),
        items=episode_count,
        append_text=episode_context,
    )


# ---------------------------------------------------------------------------
# Elastic finalization boundary (centralized slack release)
# ---------------------------------------------------------------------------


def finalize_section(budget: Any, name: str) -> None:
    """Release ``name``'s unused budget into the elastic pool.

    Centralizes the former per-stage
    ``if hasattr(budget, "mark_section_finalized"): ...`` policy branch so
    content stages no longer carry budget-shape knowledge. A no-op for the
    legacy non-elastic budgets that lack the method.
    """
    marker = getattr(budget, "mark_section_finalized", None)
    if marker is not None:
        marker(name)


# ---------------------------------------------------------------------------
# History-emit byte selection + lumpy anchoring (production stage)
# ---------------------------------------------------------------------------


def emit_content_for_msg(
    msg: Dict[str, Any],
    wrap_user_input: Callable[[str], str],
) -> str:
    """Use the exact canonical projection the provider-history formatter uses."""
    return project_conversation_message(msg, wrap_user_input)[1]


def _anchor_message_tokens(
    history: List[Dict[str, Any]],
    count_msg_tokens: Callable[[Dict[str, Any]], int],
) -> List[int]:
    return [count_msg_tokens(m) + _MESSAGE_OVERHEAD for m in history]


def lumpy_history_tokens(
    history: List[Dict[str, Any]],
    *,
    count_msg_tokens: Callable[[Dict[str, Any]], int],
) -> int:
    """What :func:`compute_lumpy_anchor` counts ``history`` as.

    A ceiling of at least this keeps the anchor at 0.
    """
    return sum(_anchor_message_tokens(history, count_msg_tokens))


def compute_lumpy_anchor(
    history: List[Dict[str, Any]],
    max_tokens: int,
    *,
    prune_target_frac: float,
    count_msg_tokens: Callable[[Dict[str, Any]], int],
) -> int:
    """Compute the oldest-message index to KEEP for a cache-stable window.

    When the full history fits the ceiling, returns 0 (include all). When
    it doesn't, advances the anchor in chunks of
    ``(1 - prune_target_frac) * max_tokens`` so the anchor stays put across
    multiple turns of growth before jumping forward. That hysteresis is
    the whole point: the prefix at ``messages[-2]`` / ``messages[-4]`` is
    byte-stable across the turns between anchor jumps, so Anthropic's
    position-indexed cache markers compound.

    ``count_msg_tokens`` must count the SAME bytes the formatter emits
    (see :func:`emit_content_for_msg`); the caller adds the per-message
    overhead here so the estimate matches ``count_messages``.
    """
    if not history or max_tokens <= 0:
        return 0
    msg_tokens = _anchor_message_tokens(history, count_msg_tokens)
    total = sum(msg_tokens)
    if total <= max_tokens:
        return 0
    chunk = max(1, int(max_tokens * (1.0 - prune_target_frac)))
    overage = total - max_tokens
    # Round drop UP to the next chunk boundary so the anchor only advances
    # in lumpy steps. Between steps, overage growth within a chunk's worth
    # of tokens leaves the anchor untouched.
    chunks = max(1, math.ceil(overage / chunk))
    target_drop = chunks * chunk
    dropped = 0
    anchor = 0
    while anchor < len(history) - 1 and dropped < target_drop:
        dropped += msg_tokens[anchor]
        anchor += 1
    return anchor


# ---------------------------------------------------------------------------
# Durable salvage span (production stage — fail-closed boundary input)
# ---------------------------------------------------------------------------


@dataclass
class PrunedSpan:
    """The leading history messages that left the model-visible slice.

    ``dropped_messages`` contains only rows with durable integer ids because
    those are the only rows the salvage transaction can link.  The aggregate
    counters preserve the full prune shape so diagnostics never describe a
    mixed persistent/in-memory span as fully salvageable.
    """

    dropped_messages: List[Dict[str, Any]]
    dropped_ids: List[int]
    token_estimate: int
    session_id: Optional[str]
    total_dropped_count: int
    unmappable_count: int


def compute_pruned_span(
    history: List[Dict[str, Any]],
    formatted_history: List[Dict[str, Any]],
    count_tokens: Callable[[str], int],
) -> Optional[PrunedSpan]:
    """Identify the oldest span pruned from the model-visible history.

    Returns ``None`` only when nothing was dropped. Rows without durable
    integer ids remain represented by ``unmappable_count`` but are excluded
    from ``dropped_messages`` and the token estimate passed to the salvage
    transaction. The session id is derived from the first dropped row carrying
    it, including an id-less row, so a mixed span's marker stays scoped to the
    already session-filtered acquisition input (#713).
    """
    dropped_count = len(history) - len(formatted_history)
    # A marked question still represents its original row. Retiring it now
    # would leave a detached answer on the next load. The same applies when
    # a pin alone holds a reply: retire only complete older exchanges.
    if formatted_history and getattr(formatted_history[0], "question_cut", False):
        for index in range(dropped_count - 1, -1, -1):
            if opens_exchange(history[index]):
                dropped_count = index
                break
    if dropped_count <= 0:
        return None
    dropped = history[:dropped_count]
    mappable = [
        m
        for m in dropped
        if isinstance(m.get("id"), int) and not isinstance(m.get("id"), bool)
    ]
    dropped_ids = [m["id"] for m in mappable]
    token_estimate = sum(
        count_tokens(m.get("content", "") or "") + _MESSAGE_OVERHEAD
        for m in mappable
    )
    session_id: Optional[str] = None
    for m in dropped:
        meta = m.get("metadata")
        if isinstance(meta, dict):
            sid = meta.get("session_id")
            if sid:
                session_id = sid
                break
    return PrunedSpan(
        dropped_messages=mappable,
        dropped_ids=dropped_ids,
        token_estimate=token_estimate,
        session_id=session_id,
        total_dropped_count=len(dropped),
        unmappable_count=len(dropped) - len(mappable),
    )


# ---------------------------------------------------------------------------
# Microcompaction (production stage — zero-cost tool-result clearing)
# ---------------------------------------------------------------------------


def microcompact_tool_results(history: List[Dict], keep_recent: int) -> int:
    """Clear stale tool-result content from conversation history in place.

    Replaces old tool-result content with JSON markers while preserving
    ``tool_call_id`` pairing (required by LLM APIs). The most recent
    ``keep_recent`` tool results are kept intact. Runs BEFORE
    ``format_conversation_history`` normalizes roles, so ``role="tool"``
    is still identifiable.

    Returns the number of tool results cleared.
    """
    if keep_recent < 1:
        keep_recent = 1

    # Collect indices of tool result messages (preserving order)
    tool_indices: List[int] = []
    for i, msg in enumerate(history):
        if msg.get("role") != "tool":
            continue
        # Skip protected or already excluded messages
        meta = msg.get("metadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except (json.JSONDecodeError, TypeError):
                # Can't read protection flags — assume protected, skip
                continue
        if meta.get("context_priority") == "protected":
            continue
        if meta.get("excluded_from_context"):
            continue
        if meta.get("decay_protected"):
            continue
        tool_indices.append(i)

    if len(tool_indices) <= keep_recent:
        return 0

    # Keep the last N, clear the rest
    to_clear = tool_indices[:-keep_recent]
    cleared = 0
    for idx in to_clear:
        msg = history[idx]
        content = msg.get("content", "")

        # Already cleared?
        if is_cleared_tool_result(content):
            continue

        # Build informative marker
        tool_name = ""
        summary = ""
        meta = msg.get("metadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except (json.JSONDecodeError, TypeError):
                meta = {}
        tool_name = meta.get("tool_name", "")

        # Extract summary from content (first 100 chars of the result)
        if isinstance(content, str):
            summary = content[:100].replace('"', '\\"')

        marker = json.dumps(
            {
                "cleared": True,
                "tool_name": tool_name,
                "summary": summary,
                # Stable across live/dry planning and repeated turns.  A wall
                # clock here made identical histories produce different
                # model-visible bytes on every status poll.
                "cleared_at": msg.get("created_at") or "context-plan",
            }
        )
        msg["content"] = marker
        cleared += 1

    return cleared
