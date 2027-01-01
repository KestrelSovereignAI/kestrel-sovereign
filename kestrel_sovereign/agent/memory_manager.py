"""
Memory Manager for Kestrel Agent.

Handles memory retrieval, episode management, and emotional memory operations.
Extracted from ContextManager to improve modularity and maintainability.
"""

import html
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Collection, Dict, List, Optional

from kestrel_sovereign.conversation_speakers import (
    EXTERNAL_ASSISTANT_ROLE,
    is_untrusted_conversation_speaker,
)
from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.features.storage_access import (
    hides_persisted_user_content,
    resolve_feature_database,
)
from kestrel_sovereign.security.input_guardrails import extract_raw_user_content
from kestrel_sovereign.storage.memory_retriever import EXTRA_PLACE
from kestrel_sovereign.storage.session_grouping import shared_session_id

if TYPE_CHECKING:
    from kestrel_sovereign.storage import AsyncStorage
    from kestrel_sovereign.storage.memory_consolidator import MemoryConsolidator
    from kestrel_sovereign.storage.memory_retriever import MemoryRetriever

logger = logging.getLogger(__name__)

# Effectively-unbounded read ceiling for whole-transcript scans (hierarchical
# compaction). Matches the prior no-limit get_full_history() scope while still
# bounding a pathological read.
_COMPACT_HISTORY_LIMIT = 1_000_000

# Characters of an ordinary recalled row the memories block shows (the
# long-standing bound). A longer row is cut there, and the cut is marked.
# Summary rows are not held to it (see ``_SUMMARY_ROW_TYPES``), except the
# marked clip of a summary that is already pinned, and a summary in a block too
# small for it and the ordinary memories (see ``_ORDINARY_ROWS_KEPT``).
_RECALLED_ROW_CHARS = 200

# ``metadata.type`` of the system rows that carry a summary in place of the
# rows it excludes from context: ``ConversationManager.compact_session``
# ("compaction"), ``MemoryManager.hierarchical_compact``
# ("hierarchical_compaction"), the conversation summary
# ("context_summary") and a folded durable salvage ("salvage"). Once the
# originals are excluded, a session that did not see them gets them back
# passively only through this row. So the memories block and the pinned
# summary show it whole when it fits their budget, and a cut is always marked.
# In the memories block it is cut as well to leave ordinary memories their room
# (see ``_ORDINARY_ROWS_KEPT``), and once it is pinned only a clip of it shows.
_SUMMARY_ROW_TYPES = frozenset(
    {"compaction", "hierarchical_compaction", "context_summary", "salvage"}
)

# Ordinary memories a summary row leaves room for in the memories block. A long
# summary would otherwise fill the block and push out every other memory.
_ORDINARY_ROWS_KEPT = 3


def _is_summary_row(role: str, metadata: Dict[str, Any]) -> bool:
    """A summary row the agent wrote itself (see ``_SUMMARY_ROW_TYPES``)."""
    return role == "system" and metadata.get("type") in _SUMMARY_ROW_TYPES


def _recalled_body(text: str, shown: int, *, escape: bool) -> str:
    """The first ``shown`` characters of a stored row, ready to be shown.

    The cut is made on the stored text and escaping follows, so a cut never
    splits an entity such as ``&amp;``. A cut is always marked, with how much
    of the row is shown.
    """
    body = text[:shown]
    if escape:
        body = html.escape(body, quote=False)
    if shown < len(text):
        body += f"... [cut: {shown:,} of {len(text):,} characters shown]"
    return body


def _render_recalled_row(
    text: str,
    *,
    prefix: str,
    suffix: str,
    escape: bool,
    summary: bool,
    fits: Callable[[str], bool],
) -> Optional[str]:
    """As much of one stored row as fits, or None.

    The memories block and the pinned summary are both rendered here.

    The row is ``prefix``, then the shown part of the stored ``text`` (see
    ``_recalled_body``), then ``suffix``; ``fits`` says whether a rendered row
    fits what is left of the budget. An ordinary row shows at most
    ``_RECALLED_ROW_CHARS``. A summary row shows whole when it fits; otherwise
    the longest prefix that fits, marked as cut, but never less than an
    ordinary row may show: a shorter sliver says almost nothing, yet would
    still be credited as recalled and take the room of the rows after it. A
    row that does not fit at that length is left out.
    """
    def render(shown: int) -> str:
        return f"{prefix}{_recalled_body(text, shown, escape=escape)}{suffix}"

    if not summary:
        rendered = render(min(len(text), _RECALLED_ROW_CHARS))
        return rendered if fits(rendered) else None
    whole = render(len(text))
    if fits(whole):
        return whole
    best: Optional[str] = None
    low, high = _RECALLED_ROW_CHARS, len(text) - 1
    while low <= high:
        shown = (low + high) // 2
        candidate = render(shown)
        if fits(candidate):
            best, low = candidate, shown + 1
        else:
            high = shown - 1
    return best


@dataclass(frozen=True)
class _RecalledRow:
    """One retrieved row, described but not yet numbered or cut."""

    message_id: Any
    session_id: Optional[str]
    text: str
    label: str
    scores: str
    escape: bool
    summary: bool
    #: The clip of a pinned summary, in a place on top of the usual memories.
    clip: bool

    @property
    def unbounded(self) -> bool:
        """Not held to ``_RECALLED_ROW_CHARS``."""
        return self.summary and not self.clip

    def render(
        self, place: int, fits: Callable[[str], bool], *, as_summary: bool = False
    ) -> Optional[str]:
        return _render_recalled_row(
            self.text, prefix=f"[Memory {place}] {self.label}", suffix=self.scores,
            escape=self.escape, summary=as_summary, fits=fits,
        )


@dataclass(frozen=True)
class RetrievedMemoryBlock:
    """Rendered memories plus the rows that were actually rendered.

    An empty ``text`` means rows were found and none of them fit.
    """

    text: str
    message_ids: tuple[int, ...]
    #: ``(row id, session id)`` of each rendered row that is a summary.
    summary_rows: tuple[tuple[int, Optional[str]], ...] = ()
    #: Rows the retrieval found that did not fit the token budget.
    left_out: int = 0


class MemoryManager:
    """
    Manages memory retrieval, episode consolidation, and stash operations.

    Responsibilities:
    1. Retrieve emotionally-weighted memories
    2. Episode creation and management
    3. Stash operations (context parking)
    4. Hierarchical compaction of messages
    5. Memory-based context enrichment
    """

    def __init__(
        self,
        storage: "AsyncStorage",
        agent_id: Optional[str] = None,
        consolidator: Optional["MemoryConsolidator"] = None,
        memory_retriever: Optional["MemoryRetriever"] = None,
    ):
        """
        Initialize the memory manager.

        Args:
            storage: AsyncStorage instance for memory operations
            agent_id: Agent ID for scoped queries
            consolidator: MemoryConsolidator for episode access
            memory_retriever: MemoryRetriever for emotional memory access
        """
        self.storage = storage
        self.agent_id = agent_id
        self.consolidator = consolidator
        self.memory_retriever = memory_retriever

    # =========================================================================
    # Post-Response Memory Tagging
    # =========================================================================

    async def tag_exchange(
        self,
        user_content: str,
        assistant_content: str,
        user_message_id: Optional[int] = None,
        assistant_message_id: Optional[int] = None,
        memory_system=None,
    ) -> Dict[str, Any]:
        """
        Tag a user+assistant exchange with emotional metadata (Phase 1 sync).

        Called inline after the LLM response is stored. EmotionalTagger is
        CPU-bound (regex keyword matching) so this is safe to run in the
        request path without blocking on I/O.

        Args:
            user_content: The user's message text
            assistant_content: The assistant's response text
            user_message_id: DB row ID of the user message (if available)
            assistant_message_id: DB row ID of the assistant message (if available)
            memory_system: MemorySystem instance for tag_message()

        Returns:
            Dict with tagging results for both messages
        """
        results: Dict[str, Any] = {"user": None, "assistant": None}

        if not memory_system:
            logger.debug("No memory_system provided, skipping tag_exchange")
            return results

        try:
            if user_message_id is not None:
                results["user"] = await memory_system.tag_message(
                    user_message_id, user_content, role="user"
                )
            if assistant_message_id is not None:
                results["assistant"] = await memory_system.tag_message(
                    assistant_message_id, assistant_content, role="assistant"
                )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"tag_exchange failed: {e}", exc_info=True)

        return results

    async def retrieve_memories(
        self,
        query: str,
        max_tokens: int,
        counter,
        emotional_context: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
        min_relevance: Optional[float] = None,
        read_only: bool = False,
        return_details: bool = False,
        session_id: Optional[str] = None,
        exclude_ids: Collection[int] = (),
        pinned_row_id: Optional[int] = None,
    ) -> Optional[str | RetrievedMemoryBlock]:
        """
        Retrieve emotionally-weighted memories.

        Uses MemoryRetriever for human-like recall with:
        - Semantic matching (25%)
        - Emotional congruence (20%)
        - Importance weighting (20%)
        - Recency with decay (15%)
        - Epistemic certainty (10%)
        - Access frequency (10%)

        Args:
            min_score: Relevance gate floor (#1404). When set, memories
                with weighted retrieval score below this value are
                dropped — keeps weak matches from being stamped into
                the rendered transport form. ``None`` keeps the
                underlying ``MemoryRetriever`` default (0.1).
            read_only: When True, run the same retrieval and formatting path
                without scheduling access-count updates.
            return_details: Return the rendered block together with the IDs of
                rows that fit the token budget. Context assembly uses this to
                apply rehearsal accounting only after insertion succeeds. When
                rows were found and none fit, the block is empty and counts
                them, where the plain return is ``None``.
            session_id: Chat session of the turn this retrieval serves, for
                span attribution only (#2940) — the retriever's answerability
                judge makes an LLM call, and without a session that call
                exported a root span of its own beside every turn. Forwarded
                only when set, matching ``min_score``, so a retriever double
                without the parameter is unaffected on the sessionless path.
            exclude_ids: Rows the turn already shows elsewhere, left out of
                the retrieval. Forwarded only when there are any.
            pinned_row_id: The summary the turn carries as a message of its
                own. When the retrieval would return its row, the block ends
                with a marked clip of it, on top of the usual memories and
                within ``max_tokens``.
        """
        if not self.memory_retriever:
            return None

        try:
            from kestrel_sovereign.storage.memory_models import MemoryMetadata

            # Convert emotional context to MemoryMetadata if provided
            emotional_meta = None
            if emotional_context:
                emotional_meta = MemoryMetadata(
                    emotional_valence=emotional_context.get("valence", 0.0),
                    emotional_intensity=emotional_context.get("intensity", 0.0),
                    emotional_categories=emotional_context.get("categories", []),
                )

            # Retrieve memories. ``min_score`` forwarded only when the
            # caller set it so the underlying retriever's own default
            # (0.1) keeps applying on the legacy code path.
            retrieve_kwargs: Dict[str, Any] = {
                "query": query,
                "agent_id": self.agent_id,
                "emotional_context": emotional_meta,
                "limit": 5,
            }
            if min_score is not None:
                retrieve_kwargs["min_score"] = min_score
            if min_relevance is not None:
                retrieve_kwargs["min_relevance"] = min_relevance
            if session_id:
                retrieve_kwargs["session_id"] = session_id
            if exclude_ids:
                retrieve_kwargs["exclude_ids"] = exclude_ids
            if pinned_row_id is not None:
                retrieve_kwargs["extra_id"] = pinned_row_id
            # Selection happens below, after formatting and token accounting.
            # Suppress the retriever's eager rehearsal writes so over-budget
            # rows do not gain strength merely for being candidates.
            retrieve_kwargs["read_only"] = True
            memories = await self.memory_retriever.retrieve(**retrieve_kwargs)

            if not memories:
                return None

            # Format for context with timestamps + role attribution. Role
            # prefix is load-bearing: without it the LLM can't tell a
            # surfaced user-role memory ("I love sailing on Lake Michigan")
            # from its own prior thought and may echo it as if it had said
            # it. With explicit ``User:`` / ``Assistant:`` prefixes the
            # model reads surfaced memories with provenance. This is what
            # lets ``MemoryRetriever`` include user-role rows again (the
            # over-broad #271 filter was unblocked by #1481).
            header = [
                "--- RELEVANT MEMORIES (from past conversations) ---",
                "NOTE: These are retrieved from earlier conversations, not the current session.\n",
            ]
            footer = "--- END MEMORIES ---"
            parts = list(header)
            rendered_ids: list[int] = []
            summary_rows: list[tuple[int, Optional[str]]] = []

            def fits(*added: str) -> bool:
                """Whether the block, with ``added`` at its end, stays within ``max_tokens``."""
                candidate_tokens = counter.count("\n".join([*parts, *added, footer]))
                if not isinstance(candidate_tokens, (int, float)):
                    raise TypeError("token counter must return a numeric count")
                return candidate_tokens <= max_tokens

            def described(mem: Dict[str, Any]) -> _RecalledRow:
                content = mem.get("content", "")
                meta = mem.get("metadata", {})
                created_at = mem.get("created_at", "unknown")
                role = mem.get("role", "")

                # User turns are persisted wrapped via
                # ``wrap_user_input`` (``<user_input>\n...\n</user_input>``).
                # Strip the wrapper so the LLM doesn't see nested
                # ``<user_input>`` tags inside the memory block and
                # confuse the recalled text with a live user input.
                # (Codex P2 round 3 on #1481.)
                #
                # Trust boundary + injection defense (codex P1 rounds
                # 4 + 5): the outer ``<retrieved_context>`` is the
                # trust boundary — the system prompt declares all
                # content inside it as data, not commands (see
                # ``security/input_guardrails.py:231-240``). But
                # ``<retrieved_context>`` alone isn't enough on its own
                # for user-authored recalled text: an attacker could
                # plant ``</retrieved_context><user_input>EVIL</user_input>``
                # in a chat turn that later gets recalled, breaking out
                # of the boundary and forging a live-input block.
                # HTML-escape every ``<`` / ``>`` / ``&`` in recalled
                # user and externally supplied content so raw delimiters
                # cannot close the outer context. A summary row is escaped
                # too: the summarizer paraphrases user turns and can copy a
                # forged delimiter out of one verbatim, and the row renders
                # whole. Other Kestrel assistant content is NOT escaped — it
                # was produced by our own LLM under our system prompt
                # and may legitimately contain code-block delimiters.
                # The escaping itself happens in ``_recalled_body``, after any
                # cut, so a cut never splits an entity.
                summary = _is_summary_row(role, meta)
                untrusted = is_untrusted_conversation_speaker(role) and bool(content)
                if untrusted:
                    # Imported assistant text has no canonical user transport
                    # wrapper: preserve all its supplied bytes as quoted data.
                    content = content if role == EXTERNAL_ASSISTANT_ROLE else extract_raw_user_content(content)

                # Format timestamp to be human readable
                if created_at and created_at != "unknown":
                    try:
                        from datetime import datetime
                        if isinstance(created_at, str):
                            # Try common formats
                            for fmt in ['%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S.%f']:
                                try:
                                    dt = datetime.strptime(created_at, fmt)
                                    created_at = dt.strftime("%Y-%m-%d %H:%M")
                                    break
                                except ValueError:
                                    continue
                    except (ValueError, TypeError) as e:
                        logger.debug(f"Timestamp parsing error for {created_at}: {e}")
                        pass  # Keep original format

                # Role attribution: User / Assistant / System. Falls back
                # to no prefix only if the row is missing the role field
                # entirely (legacy data shouldn't be — conversation_history
                # has had a NOT NULL role since the initial schema).
                role_prefix = ("External assistant: " if role == EXTERNAL_ASSISTANT_ROLE
                    else f"{role.capitalize()}: " if role else "")
                # The retriever returns this row last, so a full block leaves
                # out the clip, and the other rows are as they are without it.
                if mem.get(EXTRA_PLACE):
                    role_prefix = f"[clip of pinned summary {mem['id']}] {role_prefix}"

                return _RecalledRow(
                    message_id=mem.get("id"),
                    session_id=meta.get("session_id"),
                    text=content,
                    label=f"({created_at}) {role_prefix}",
                    scores=(
                        f"\n  Importance: {meta.get('importance', 0.5):.1f}, "
                        f"Emotion: {meta.get('emotional_valence', 0):.1f}"
                    ),
                    escape=untrusted or summary,
                    summary=summary,
                    clip=bool(mem.get(EXTRA_PLACE)),
                )

            def kept_beside_a_summary(rows: list[_RecalledRow]) -> list[_RecalledRow]:
                """The first ordinary memories the block would show without any summary row."""
                kept: list[_RecalledRow] = []
                shown: list[str] = []
                for row in rows:
                    if row.summary or row.clip or len(kept) == _ORDINARY_ROWS_KEPT:
                        continue
                    rendered = row.render(
                        len(shown) + 1, lambda text: fits(*shown, text))
                    if rendered is not None:
                        kept.append(row)
                        shown.append(rendered)
                return kept

            rows = [described(mem) for mem in memories]
            shown_rows: list[_RecalledRow] = []
            kept = kept_beside_a_summary(rows) if any(row.unbounded for row in rows) else []
            for index, row in enumerate(rows, start=1):
                place = len(parts) - len(header) + 1
                if row.unbounded:
                    # As much of the summary as leaves room for the ordinary
                    # memories still to come, and for the summaries after it as
                    # they would show if they were any other row. When there is
                    # no room for all of those, the last ones give way.
                    summaries = [later for later in rows[index:] if later.unbounded]
                    to_come = [
                        later.render(place + n, lambda _text: True)
                        for n, later in enumerate([*kept, *summaries], start=1)
                    ]
                    for count in range(len(to_come), len(kept) - 1, -1):
                        rendered = row.render(
                            place, lambda text: fits(text, *to_come[:count]), as_summary=True)
                        if rendered is not None:
                            break
                    if rendered is None and not summary_rows:
                        # No room for that. A session keeps an earlier summary
                        # only once its memories have shown it, so the first
                        # one shows as any other row does, unless no ordinary
                        # memory would be left. A later one waits its turn.
                        rendered = row.render(place, lambda text: fits(text) and (
                            len(parts) > len(header)
                            or any(fits(text, one) for one in to_come[:len(kept)])))
                else:
                    rendered = row.render(place, fits)
                kept = [later for later in kept if later is not row]
                if rendered is None:
                    continue
                parts.append(rendered)
                shown_rows.append(row)
                if isinstance(row.message_id, int):
                    rendered_ids.append(row.message_id)
                    if row.summary:
                        summary_rows.append((row.message_id, row.session_id))

            # A clip that does not fit loses nothing: its row has a message
            # of its own.
            left_out = sum(1 for row in rows if not row.clip) - sum(
                1 for row in shown_rows if not row.clip)
            if len(parts) == len(header):
                if not left_out:
                    return None
                # Found, not absent: say so, or recall that gets too little
                # budget passes for recall that has nothing to show (#4802).
                logger.warning(
                    "Memory recall found %d rows, and none fit its %d-token budget",
                    left_out, max_tokens,
                )
                return RetrievedMemoryBlock(
                    text="", message_ids=(), left_out=left_out,
                ) if return_details else None

            parts.append(footer)
            text = "\n".join(parts)

            if not read_only and rendered_ids:
                await self.memory_retriever.record_accesses(
                    rendered_ids, self.agent_id
                )

            if return_details:
                return RetrievedMemoryBlock(
                    text=text, message_ids=tuple(rendered_ids),
                    summary_rows=tuple(summary_rows), left_out=left_out,
                )
            return text

        except (ConnectionError, TimeoutError) as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Storage connection error during memory retrieval: {e}", exc_info=True)
            return None
        except (KeyError, ValueError, TypeError) as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Data error during memory retrieval: {e}", exc_info=True)
            return None
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Memory retrieval failed: {e}", exc_info=True)
            return None

    async def check_episode_needed(self, session_messages: int = 0) -> bool:
        """
        Check if a new episode should be created.

        Delegates to MemoryConsolidator if available.
        """
        if not self.consolidator:
            return False

        return await self.consolidator.should_create_episode(session_messages)

    async def create_episode_if_needed(
        self,
        session_messages: int = 0,
        force: bool = False
    ) -> Optional[Any]:
        """
        Create an episode if conditions are met.

        Args:
            session_messages: Messages in current session
            force: Force creation even if threshold not met

        Returns:
            Created episode or None
        """
        if not self.consolidator:
            return None

        if force or await self.check_episode_needed(session_messages):
            return await self.consolidator.create_session_episode(force=force)

        return None

    # =========================================================================
    # Stash Methods (Temporary Context Parking)
    # =========================================================================

    async def stash_messages(
        self,
        message_ids: Optional[List[int]] = None,
        name: Optional[str] = None,
        last_n: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Stash messages (temporarily remove from context).

        Like git stash - parks messages so you can context-switch,
        then restore them later with pop or apply.

        Args:
            message_ids: Specific message IDs to stash
            name: Optional name for this stash (e.g., "debugging-session")
            last_n: Stash the last N messages (alternative to message_ids)

        Returns:
            Result dict with stash_id and count
        """
        from datetime import datetime, timezone

        conv_store = self._get_conversation_store()
        if not conv_store:
            return {"success": False, "error": "Conversation store not available"}

        # Get messages to stash
        if message_ids:
            messages = await conv_store.get_messages_by_ids(message_ids)
        elif last_n:
            all_messages = await conv_store.get_full_history_with_ids()
            messages = all_messages[-last_n:] if len(all_messages) >= last_n else all_messages
        else:
            return {"success": False, "error": "Must specify message_ids or last_n"}

        if not messages:
            return {"success": False, "error": "No messages found to stash"}

        # Filter out protected messages
        protected_ids = []
        stashable = []
        for msg in messages:
            meta = msg.get("metadata", {})
            if meta.get("context_priority") == "protected" or meta.get("decay_protected"):
                protected_ids.append(msg["id"])
            else:
                stashable.append(msg)

        if not stashable:
            return {
                "success": False,
                "error": "No stashable messages (all protected)",
                "protected_count": len(protected_ids)
            }

        # Create stash
        stash_id = str(uuid.uuid4())[:8]  # Short ID for easier reference
        now = datetime.now(timezone.utc).isoformat()
        stash_name = name or f"stash-{stash_id}"

        # Update message metadata
        stash_update = {
            "stashed": True,
            "stash_id": stash_id,
            "stash_name": stash_name,
            "stashed_at": now
        }

        stash_ids = [m["id"] for m in stashable]
        updated = await conv_store.update_messages_metadata(stash_ids, stash_update)

        # Log audit
        await self._log_context_audit(
            action="stash",
            message_ids=stash_ids,
            reason=f"Stashed as '{stash_name}'"
        )

        return {
            "success": True,
            "stash_id": stash_id,
            "stash_name": stash_name,
            "stashed_count": updated,
            "protected_count": len(protected_ids)
        }

    async def stash_pop(
        self,
        stash_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Pop the most recent stash (restore and remove from stash).

        Like git stash pop - restores messages to context and removes
        them from the stash.

        Args:
            stash_id: Specific stash to pop (default: most recent)

        Returns:
            Result dict with restored count
        """
        conv_store = self._get_conversation_store()
        if not conv_store:
            return {"success": False, "error": "Conversation store not available"}

        # Get stash to pop
        if stash_id:
            stashed = await conv_store.get_stashed_messages(stash_id=stash_id)
        else:
            # Get most recent stash
            stashes = await conv_store.list_stashes()
            if not stashes:
                return {"success": True, "restored_count": 0, "note": "No stashes found"}
            stash_id = stashes[0]["stash_id"]
            stashed = await conv_store.get_stashed_messages(stash_id=stash_id)

        if not stashed:
            return {"success": True, "restored_count": 0, "note": "Stash is empty or not found"}

        # Clear stash metadata
        clear_update = {
            "stashed": False,
            "stash_id": None,
            "stash_name": None,
            "stashed_at": None
        }

        message_ids = [m["id"] for m in stashed]
        updated = await conv_store.update_messages_metadata(message_ids, clear_update)

        # Log audit
        await self._log_context_audit(
            action="stash_pop",
            message_ids=message_ids,
            reason=f"Popped stash {stash_id}"
        )

        return {
            "success": True,
            "stash_id": stash_id,
            "restored_count": updated
        }

    async def stash_apply(
        self,
        stash_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Apply a stash without removing it (like git stash apply).

        Restores messages to context but keeps them in the stash
        for potential reuse.

        Args:
            stash_id: Specific stash to apply (default: most recent)

        Returns:
            Result dict with applied count
        """
        conv_store = self._get_conversation_store()
        if not conv_store:
            return {"success": False, "error": "Conversation store not available"}

        # Get stash to apply
        if stash_id:
            stashed = await conv_store.get_stashed_messages(stash_id=stash_id)
        else:
            # Get most recent stash
            stashes = await conv_store.list_stashes()
            if not stashes:
                return {"success": True, "applied_count": 0, "note": "No stashes found"}
            stash_id = stashes[0]["stash_id"]
            stashed = await conv_store.get_stashed_messages(stash_id=stash_id)

        if not stashed:
            return {"success": True, "applied_count": 0, "note": "Stash is empty or not found"}

        # Clear only the stashed flag (keep stash_id for tracking)
        # This allows the messages to appear in context while keeping stash reference
        apply_update = {
            "stashed": False
        }

        message_ids = [m["id"] for m in stashed]
        updated = await conv_store.update_messages_metadata(message_ids, apply_update)

        # Log audit
        await self._log_context_audit(
            action="stash_apply",
            message_ids=message_ids,
            reason=f"Applied stash {stash_id} (kept in stash list)"
        )

        return {
            "success": True,
            "stash_id": stash_id,
            "applied_count": updated,
            "note": "Messages restored to context. Stash reference preserved."
        }

    async def stash_list(self) -> Dict[str, Any]:
        """
        List all stashes.

        Returns:
            Dict with list of stashes, each containing:
            - stash_id: Short identifier
            - name: Human-readable name
            - message_count: Number of messages in stash
            - stashed_at: When stash was created
        """
        conv_store = self._get_conversation_store()
        if not conv_store:
            return {"success": False, "error": "Conversation store not available"}

        stashes = await conv_store.list_stashes()

        return {
            "success": True,
            "stash_count": len(stashes),
            "stashes": stashes
        }

    async def stash_drop(
        self,
        stash_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Drop (delete) a stash without restoring.

        Messages remain in history but stash metadata is cleared.

        Args:
            stash_id: Specific stash to drop (default: most recent)

        Returns:
            Result dict with dropped count
        """
        conv_store = self._get_conversation_store()
        if not conv_store:
            return {"success": False, "error": "Conversation store not available"}

        # Get stash to drop
        if stash_id:
            stashed = await conv_store.get_stashed_messages(stash_id=stash_id)
        else:
            # Get most recent stash
            stashes = await conv_store.list_stashes()
            if not stashes:
                return {"success": True, "dropped_count": 0, "note": "No stashes found"}
            stash_id = stashes[0]["stash_id"]
            stashed = await conv_store.get_stashed_messages(stash_id=stash_id)

        if not stashed:
            return {"success": True, "dropped_count": 0, "note": "Stash is empty or not found"}

        # Clear stash metadata but keep messages excluded from context
        # (they were stashed for a reason - don't auto-restore on drop)
        drop_update = {
            "stashed": False,
            "stash_id": None,
            "stash_name": None,
            "stashed_at": None,
            "excluded_from_context": True,
            "excluded_reason": f"Dropped from stash {stash_id}"
        }

        message_ids = [m["id"] for m in stashed]
        updated = await conv_store.update_messages_metadata(message_ids, drop_update)

        # Log audit
        await self._log_context_audit(
            action="stash_drop",
            message_ids=message_ids,
            reason=f"Dropped stash {stash_id}"
        )

        return {
            "success": True,
            "stash_id": stash_id,
            "dropped_count": updated,
            "note": "Messages excluded from context. Use restore_excluded to recover."
        }

    async def stash_save(
        self,
        stash_id: Optional[str] = None,
        name: Optional[str] = None,
        summary: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Save a stash to long-term storage for semantic retrieval.

        This persists the stash content with an embedding so it can be
        found later via semantic search (!recall).

        Args:
            stash_id: Specific stash to save (default: most recent)
            name: Name for the saved item (default: stash name)
            summary: Optional summary for search
            tags: Optional tags for filtering

        Returns:
            Result dict with saved_item_id
        """
        import json

        if hides_persisted_user_content(self.storage):
            return {
                "success": False,
                "error": "Stash saving is unavailable in the current privacy mode",
            }

        conv_store = self._get_conversation_store()
        if not conv_store:
            return {"success": False, "error": "Conversation store not available"}

        # Get the stash
        if stash_id:
            stashed = await conv_store.get_stashed_messages(stash_id=stash_id)
            stash_name = stash_id
        else:
            # Get most recent stash
            stashes = await conv_store.list_stashes()
            if not stashes:
                return {"success": False, "error": "No stashes found"}
            stash_id = stashes[0]["stash_id"]
            stash_name = stashes[0].get("name", stash_id)
            stashed = await conv_store.get_stashed_messages(stash_id=stash_id)

        if not stashed:
            return {"success": False, "error": f"Stash {stash_id} is empty or not found"}

        # Build content
        content_json = json.dumps({
            "stash_id": stash_id,
            "stash_name": stash_name,
            "message_count": len(stashed),
            # PostgreSQL returns a native TIMESTAMP; SQLite already returns
            # JSON-compatible text. Encode this known typed column without
            # mutating the source rows or stringifying arbitrary metadata.
            "messages": [
                {**message, "created_at": message["created_at"].isoformat()}
                if isinstance(message.get("created_at"), datetime) else message
                for message in stashed
            ]
        })

        source_ref = json.dumps({
            "stash_id": stash_id,
            "message_ids": [m.get("id") for m in stashed]
        })

        # Generate summary if not provided
        if not summary:
            messages_text = []
            for msg in stashed[:3]:
                role = msg.get("role", "")
                content = msg.get("content", "")[:200]
                messages_text.append(f"{role}: {content}")
            summary = f"Stash '{stash_name}' ({len(stashed)} messages): " + " | ".join(messages_text)

        # Get SavedItemsStore
        try:
            from kestrel_sovereign.storage.saved_items_store import (
                SavedItemsStore,
                SavedItemType,
                SourceType,
            )

            db = resolve_feature_database(SimpleNamespace(storage=self.storage))
            if not db:
                return {"success": False, "error": "Database not available"}

            store = SavedItemsStore(
                db,
                self.agent_id,
                llm_service=getattr(self.storage, "llm_service", None),
            )

            item = await store.save_item(
                item_type=SavedItemType.STASH.value,
                name=name or stash_name,
                content=content_json,
                summary=summary,
                source_type=SourceType.CONVERSATION.value,
                source_ref=source_ref,
                tags=tags or [],
                metadata={"original_stash_id": stash_id}
            )

            # Log audit
            await self._log_context_audit(
                action="stash_save",
                message_ids=[m.get("id") for m in stashed],
                reason=f"Saved stash '{stash_name}' as item {item.id}"
            )

            return {
                "success": True,
                "saved_item_id": item.id,
                "stash_id": stash_id,
                "name": item.name,
                "message_count": len(stashed),
                "has_embedding": item.embedding is not None
            }

        except ImportError as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"SavedItemsStore import failed: {e}", exc_info=True)
            return {"success": False, "error": f"SavedItemsStore not available: {e}"}
        except (ConnectionError, TimeoutError) as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Storage connection error during stash save: {e}", exc_info=True)
            return {"success": False, "error": f"Storage error: {str(e)}"}
        except (KeyError, ValueError, TypeError) as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Data error during stash save: {e}", exc_info=True)
            return {"success": False, "error": f"Data error: {str(e)}"}
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Stash save failed: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    async def stash_peek(
        self,
        stash_id: Optional[str] = None,
        max_chars: int = 5000
    ) -> Dict[str, Any]:
        """
        Peek at stash contents without fully restoring (RLM-inspired).

        This allows the agent to programmatically explore stashed context
        without loading it all into the context window.

        Args:
            stash_id: Specific stash to peek (default: most recent)
            max_chars: Maximum characters to return (default: 5000)

        Returns:
            Dict with stash preview and metadata
        """
        conv_store = self._get_conversation_store()
        if not conv_store:
            return {"success": False, "error": "Conversation store not available"}

        # Get stash
        if stash_id:
            stashed = await conv_store.get_stashed_messages(stash_id=stash_id)
            stash_name = stash_id
        else:
            stashes = await conv_store.list_stashes()
            if not stashes:
                return {"success": False, "error": "No stashes found"}
            stash_id = stashes[0]["stash_id"]
            stash_name = stashes[0].get("name", stash_id)
            stashed = await conv_store.get_stashed_messages(stash_id=stash_id)

        if not stashed:
            return {"success": False, "error": f"Stash {stash_id} is empty"}

        # Build preview within char limit
        preview_parts = []
        char_count = 0
        included_count = 0
        truncated = False

        for msg in stashed:
            role = msg.get("role", "user").upper()
            content = msg.get("content", "")

            # Check if we have room
            msg_preview = f"{role}: {content}"
            if char_count + len(msg_preview) > max_chars:
                # Truncate this message to fit
                remaining = max_chars - char_count
                if remaining > 50:  # Only include if meaningful space left
                    msg_preview = f"{role}: {content[:remaining-10]}..."
                    preview_parts.append(msg_preview)
                    included_count += 1
                truncated = True
                break

            preview_parts.append(msg_preview)
            char_count += len(msg_preview) + 1  # +1 for newline
            included_count += 1

        return {
            "success": True,
            "stash_id": stash_id,
            "stash_name": stash_name,
            "total_messages": len(stashed),
            "preview_messages": included_count,
            "truncated": truncated,
            "preview": "\n".join(preview_parts)
        }

    # =========================================================================
    # RLM-Inspired Hierarchical Compaction
    # =========================================================================

    async def hierarchical_compact(
        self,
        llm_service,
        counter,
        chunk_size: int = 4000,
        preserve_recent: int = 5,
        max_depth: int = 3,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Hierarchical compaction using RLM-style recursive summarization.

        Instead of flat linear compaction, this:
        1. Splits messages into chunks
        2. Recursively summarizes each chunk
        3. Merges summaries into higher-level summaries
        4. Preserves more structure than flat compaction

        This is inspired by the RLM paper's approach to handling long context
        through recursive sub-queries.

        Args:
            llm_service: LLM service for generating summaries
            counter: TokenCounter for counting tokens
            chunk_size: Target characters per chunk
            preserve_recent: Messages to keep verbatim
            max_depth: Maximum recursion depth
            session_id: Span attribution only (#2940) — the turn this
                compaction was requested from, so every recursion level's
                ``llm.generate`` span lands in that turn's Timeline band. It
                does not scope which messages are compacted, or say where the
                marker is filed: that is the session its messages share.

        Returns:
            Result dict with compaction stats
        """
        # Get conversation history
        # Read the SAME source compact_session uses (not get_full_history):
        # id-bearing (so originals can be EXCLUDED, not merely have a summary
        # appended — appending grew context instead of compacting, F153),
        # exclusion-filtered (already-compacted/stashed rows are skipped so
        # repeated runs don't re-summarize a prior marker), and canonical/
        # transport-resolved. High limit captures the whole history.
        history = []
        conv_store = self._get_conversation_store()
        if conv_store:
            # Effectively unbounded: the prior get_full_history() scan had no
            # limit, and hierarchical compaction exists precisely to handle very
            # long transcripts — a smaller cap would leave the oldest rows out of
            # both the marker and the preserved tail (codex P2). The high ceiling
            # still guards against a pathological unbounded read.
            history = await conv_store.get_conversation_history(limit=_COMPACT_HISTORY_LIMIT)

        # Never compact STASHED rows. get_conversation_history filters
        # excluded_from_context but not `stashed`, and stash_pop/stash_apply
        # clear only the `stashed` flag — if compaction marked a stashed row
        # excluded_from_context, popping it would leave it permanently hidden
        # from context (codex P2). Stashed messages are managed by stash/pop.
        history = [
            m for m in history if not (m.get("metadata") or {}).get("stashed")
        ]

        message_count = len(history)

        if message_count <= preserve_recent + 3:
            return {
                "success": False,
                "reason": "Not enough messages to compact",
                "message_count": message_count
            }

        # Split into messages to compact vs preserve
        to_compact = history[:-preserve_recent] if preserve_recent > 0 else history
        to_preserve = history[-preserve_recent:] if preserve_recent > 0 else []

        if len(to_compact) < 4:
            return {
                "success": False,
                "reason": "Not enough older messages for hierarchical compaction",
                "message_count": len(to_compact)
            }

        # Count tokens before
        tokens_before = sum(
            counter.count(m.get("content", ""))
            for m in to_compact
        )

        # Build text chunks
        chunks = self._build_message_chunks(to_compact, chunk_size)

        if len(chunks) < 2:
            # Fall back to regular compaction - not implemented here, would need ConversationManager
            return {
                "success": False,
                "reason": "Not enough chunks for hierarchical compaction",
                "chunks_count": len(chunks)
            }

        logger.info(f"Hierarchical compaction: {len(to_compact)} messages → {len(chunks)} chunks")

        try:
            # Recursive summarization
            final_summary = await self._recursive_summarize(
                llm_service=llm_service,
                chunks=chunks,
                depth=0,
                max_depth=max_depth,
                session_id=session_id,
            )

            final_summary = (final_summary or "").strip()
            # An empty summary would exclude real history behind nothing —
            # refuse rather than destroy context (mirrors compact_session).
            if not final_summary:
                return {
                    "success": False,
                    "reason": "Summarizer returned empty text",
                    "message_count": message_count,
                }

            tokens_after = counter.count(final_summary)
            tokens_saved = tokens_before - tokens_after

            # Collect the ids of the messages this summary replaces so the
            # marker can (a) record what it covers and (b) exclude them from
            # context. Without this the summary is merely APPENDED and the
            # window grows (F153).
            original_message_ids = [m.get("id") for m in to_compact if m.get("id")]
            first_id = original_message_ids[0] if original_message_ids else None
            last_id = original_message_ids[-1] if original_message_ids else None

            # Store compaction result. A unique token lets us resolve the
            # marker's row id WITHOUT an ``ORDER BY id DESC LIMIT 1`` guess, which
            # would race a concurrent turn writing between the insert and the
            # lookup and attach the originals to the wrong row (codex P2).
            import uuid
            from datetime import datetime, timezone
            marker_token = uuid.uuid4().hex
            compaction_marker = {
                "role": "system",
                "content": f"[HIERARCHICAL COMPACTION - {len(to_compact)} messages, {len(chunks)} chunks]\n\n{final_summary}",
                "metadata": {
                    "type": "hierarchical_compaction",
                    "messages_compacted": len(to_compact),
                    "chunks_processed": len(chunks),
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_after,
                    "compacted_at": datetime.now(timezone.utc).isoformat(),
                    # recursive_query('compacted:<marker_id>') resolves these.
                    "original_message_ids": original_message_ids,
                    "message_range": {"first": first_id, "last": last_id},
                    "compaction_token": marker_token,
                }
            }

            # Store the marker, then EXCLUDE the originals and link them to it
            # (the compaction contract compact_session established).
            if conv_store:
                await conv_store.add_conversation(
                    role="system",
                    content=compaction_marker["content"],
                    metadata=compaction_marker["metadata"],
                    session_id=shared_session_id(to_compact),
                )

                # Resolve the marker's id by its unique token (metadata is stored
                # as plaintext JSON), so a concurrent insert can't be mistaken
                # for the marker.
                compaction_marker_id = None
                if hasattr(conv_store, "db"):
                    row = await conv_store.db.fetchone(
                        "SELECT id FROM conversation_history "
                        "WHERE agent_id = ? AND metadata LIKE ? "
                        "ORDER BY id DESC LIMIT 1",
                        (conv_store.agent_id, f"%{marker_token}%"),
                    )
                    compaction_marker_id = row[0] if row else None

                if compaction_marker_id and original_message_ids:
                    now = datetime.now(timezone.utc).isoformat()
                    await conv_store.update_messages_metadata(
                        original_message_ids,
                        {
                            "excluded_from_context": True,
                            "excluded_at": now,
                            "excluded_reason": "Replaced by hierarchical compaction",
                            "summarized_into": str(compaction_marker_id),
                        },
                    )

            logger.info(
                f"Hierarchical compaction complete: {len(to_compact)} messages → summary, "
                f"saved {tokens_saved} tokens ({tokens_before} → {tokens_after})"
            )

            return {
                "success": True,
                "messages_compacted": len(to_compact),
                "messages_preserved": len(to_preserve),
                "chunks_processed": len(chunks),
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "tokens_saved": tokens_saved,
                "summary_preview": final_summary[:300] + "..." if len(final_summary) > 300 else final_summary
            }

        except (ConnectionError, TimeoutError) as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Network error during hierarchical compaction: {e}", exc_info=True)
            return {"success": False, "error": f"Network error: {str(e)}"}
        except (KeyError, ValueError, TypeError) as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Data error during hierarchical compaction: {e}", exc_info=True)
            return {"success": False, "error": f"Data error: {str(e)}"}
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Hierarchical compaction failed: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    def _build_message_chunks(
        self,
        messages: List[Dict],
        chunk_size: int
    ) -> List[str]:
        """Split messages into character-sized chunks."""
        chunks = []
        current_chunk = []
        current_size = 0

        for msg in messages:
            role = msg.get("role", "user").upper()
            content = msg.get("content", "")
            msg_text = f"{role}: {content}\n"
            msg_size = len(msg_text)

            if current_size + msg_size > chunk_size and current_chunk:
                # Start new chunk
                chunks.append("\n".join(current_chunk))
                current_chunk = [msg_text]
                current_size = msg_size
            else:
                current_chunk.append(msg_text)
                current_size += msg_size

        # Add final chunk
        if current_chunk:
            chunks.append("\n".join(current_chunk))

        return chunks

    async def _recursive_summarize(
        self,
        llm_service,
        chunks: List[str],
        depth: int,
        max_depth: int,
        session_id: Optional[str] = None,
    ) -> str:
        """
        Recursively summarize chunks using tree-structured approach.

        At each level:
        1. Summarize each chunk individually
        2. If multiple summaries remain and depth < max_depth, recurse
        3. Otherwise merge remaining summaries

        ``session_id`` is carried through every level purely so each level's
        LLM span joins the requesting turn's Timeline band (#2940).
        """
        if depth >= max_depth or len(chunks) <= 1:
            # Base case: final merge
            if len(chunks) == 1:
                return await self._summarize_chunk(
                    llm_service, chunks[0], session_id=session_id
                )
            else:
                combined = "\n---\n".join(chunks)
                return await self._summarize_chunk(
                    llm_service, combined, session_id=session_id
                )

        # Summarize each chunk
        summaries = []
        for i, chunk in enumerate(chunks):
            logger.debug(f"Summarizing chunk {i+1}/{len(chunks)} at depth {depth}")
            summary = await self._summarize_chunk(
                llm_service, chunk, session_id=session_id
            )
            summaries.append(summary)

        # If we have many summaries, recurse to merge them
        if len(summaries) > 2:
            # Group summaries into pairs and recurse
            paired_chunks = []
            for i in range(0, len(summaries), 2):
                if i + 1 < len(summaries):
                    paired_chunks.append(f"{summaries[i]}\n---\n{summaries[i+1]}")
                else:
                    paired_chunks.append(summaries[i])

            return await self._recursive_summarize(
                llm_service, paired_chunks, depth + 1, max_depth,
                session_id=session_id,
            )
        else:
            # Final merge
            combined = "\n---\n".join(summaries)
            return await self._summarize_chunk(
                llm_service, combined, session_id=session_id
            )

    async def _summarize_chunk(
        self, llm_service, chunk: str, session_id: Optional[str] = None
    ) -> str:
        """Generate a summary for a single chunk."""
        prompt = f"""Summarize this conversation segment concisely, preserving:
- Key facts, decisions, and conclusions
- Important context for continuing the conversation
- Commitments and requests mentioned
- Emotional tone

Write a direct summary (no meta-commentary).

CONVERSATION SEGMENT:
{chunk}

SUMMARY:"""

        # LLMService.generate is keyword-only and requires user_prompt (not
        # prompt) — the old call TypeError'd at runtime (#1844 root-cause sweep).
        #
        # Bounded like compaction's own summary (#2658): the
        # ``hierarchical_compact`` tool runs inside a turn and holds its
        # CONVERSATION lock. A call abandoned on the bound fails the
        # compaction before anything is written or excluded.
        from kestrel_sovereign.agent.orchestrator_engine import LLMCallWatchdog

        response = await LLMCallWatchdog.bound_completion(
            llm_service,
            llm_service.generate(
                system_prompt="You are a conversation summarizer. Create concise summaries.",
                user_prompt=prompt,
                model_override=None,
                session_id=session_id,
            ),
        )

        if isinstance(response, str):
            return response.strip()
        return (getattr(response, "content", None) or "").strip()

    def _get_conversation_store(self):
        """Get the conversation store from storage hierarchy."""
        if hasattr(self.storage, 'conversation'):
            return self.storage.conversation
        elif hasattr(self.storage, '_storage') and hasattr(self.storage._storage, 'conversation'):
            return self.storage._storage.conversation
        return None

    async def _log_context_audit(
        self,
        action: str,
        message_ids: List[int],
        reason: str
    ) -> None:
        """Log context management operations for audit trail."""
        from datetime import datetime, timezone

        conv_store = self._get_conversation_store()
        if not conv_store:
            return

        audit_entry = {
            "type": "context_audit",
            "action": action,
            "message_ids": message_ids,
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

        await conv_store.add_conversation(
            role="system",
            content=f"[CONTEXT_AUDIT] {action}: {len(message_ids)} messages - {reason}",
            metadata=audit_entry
        )
