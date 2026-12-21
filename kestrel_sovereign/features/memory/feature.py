"""
Memory access tools for the Kestrel agent.

Allows the agent to search, recall, and inspect their conversation history,
RAG documents, and consolidated memory episodes. Tools are available for both
LLM function calling and explicit !commands.

Integrates with the human-like memory system:
- Emotional congruence (mood-matching retrieval)
- Importance weighting (life events stick)
- Recency with decay (Ebbinghaus forgetting curve)
- Access frequency (rehearsal effect)

@tool methods return ``kestrel_sdk.tools.result.ToolResult`` per the
kestrel-sovereign #1042 narration-honesty contract (see #1061).
"""

import asyncio
import inspect
import logging
from kestrel_sovereign.storage.async_graph_store import GraphNode
from kestrel_sovereign.storage.schema_router import RESOLVED_TO_PROPERTY
from typing import Any, Dict, List, Optional

from kestrel_sovereign.agent.context_builder import extract_raw_user_content
from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.features.base import (
    Feature,
    largest_fitting_result,
    orchestrator_result_cap,
    tool,
)
from kestrel_sovereign.features.enum_coerce import (
    STATUS_DONE_CANCELLED_ALIASES,
    normalize_choice,
)
from kestrel_sovereign.features.storage_access import (
    resolve_feature_conversation_store,
    resolve_feature_database,
)
from kestrel_sovereign.features.memory.reflection_hook import ReflectionSleepHook
from kestrel_sovereign.features.registered_recall import (
    MENTIONS_EDGE,
    RecallRefused,
    alias_limit,
    alias_refused,
    alias_result,
    fixed_recall_alias,
    read_linked_page,
    read_page,
)
from kestrel_sovereign.features.memory.search_results import (
    bounded_echo,
    fit_search_result,
    message_text,
    omission_notice,
    search_hits,
    stored_session_id,
    timestamp_text,
)
from kestrel_sovereign.storage.memory_system import (
    MemoryConsolidationTimeoutError,
    _consolidation_timeout_seconds,
)
from kestrel_sovereign.storage.memory_attestation_state import ensure_attestation_tables
from kestrel_sovereign.storage.memory_retriever import _is_user_query_echo
from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult

logger = logging.getLogger(__name__)

#: Upper bound for a message id or character offset argument: a 64-bit row id.
_MAX_ROW_ID = 2**63 - 1


def _strip_sent_form_for_recall(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip the sent-form template from user-role rows before returning
    them to the LLM via a memory-recall tool result.

    User-turn rows are persisted in their fully-rendered prompt form
    (``<retrieved_context>...</retrieved_context>\\n<user_input>...</user_input>``)
    so the conversation-history loader can replay byte-exact bytes for
    Anthropic prompt-cache stability. That's the right shape for prompt
    replay, but the wrong shape for memory recall: when an agent asks
    ``search_memory("what did we discuss")``, the model receives the
    retrieved-context block as the ``user`` content and treats the
    previous turn's retrieved memories as if the user had spoken them.

    Real-world symptom: April 28 cluster of "Based on the retrieved
    context, I can tell you that..." memories — the model paraphrasing
    its own prior retrieval block back at itself.

    Fix is local to the recall path: strip the wrappers only for
    ``role == "user"`` rows. Assistant rows are persisted as raw text
    and pass through unchanged. ``extract_raw_user_content`` is
    idempotent on legacy/raw rows.
    """
    out = []
    for msg in messages:
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            cleaned = dict(msg)
            cleaned["content"] = extract_raw_user_content(msg["content"])
            out.append(cleaned)
        else:
            out.append(msg)
    return out


def _coerce_int(value: Any, name: str, *, lo: int, hi: int) -> tuple[Optional[int], Optional[str]]:
    """Coerce a tool arg to an int in [lo, hi].

    Returns ``(value, None)`` on success or ``(None, error_string)`` so
    callers can return a ToolResult.failed without re-formatting. Used
    for the schema-aware recall tools where malformed JSON args from
    the LLM (string ``"25"``, float ``25.0``) are common. A bool is
    refused, as the generic recall read refuses one (#4261): ``True`` is
    not 1.
    """
    if isinstance(value, bool):
        return None, f"{name} must be an integer, got {value!r}"
    try:
        coerced = int(value)
    except (TypeError, ValueError):
        return None, f"{name} must be an integer, got {value!r}"
    if coerced < lo or coerced > hi:
        return None, f"{name} must be in [{lo}, {hi}], got {coerced}"
    return coerced, None


class MemoryFeature(Feature):
    """
    Memory access tools for the agent.

    Provides tools for:
    - Searching conversation history
    - Retrieving recent messages
    - Searching RAG documents (files, knowledge)
    - Getting consolidated memory episodes
    - Checking memory system status

    EPHEMERAL mode: Nothing is stored, so queries return empty results.
    """

    @property
    def tool_description(self) -> str:
        return "ALWAYS USE when asked 'do you remember', 'what did we discuss', 'recall', or any question about past conversations. Searches and retrieves conversation history with full decryption support."

    async def initialize(self):
        """Initialize the memory feature with storage references."""
        self.storage = self.agent.storage
        self._db = resolve_feature_database(self.agent)
        # The first sleep must not migrate schema after its original signal
        # journal has pinned the native destination. Prepare the hook's own
        # tables during feature initialization, before any scheduler is armed.
        await ensure_attestation_tables(self._db)
        # MemorySystem is the single facade for all memory components.
        # Lazily loaded since it's initialized on the agent after feature registration.
        self._memory_system = None
        # Agent identity (DID is the canonical source of truth)
        self.agent_id = self.agent.did
        self._lexical_backfill_task: Optional[asyncio.Task] = None
        self._lexical_backfill_result: Dict[str, Any] = {"status": "idle"}
        logger.info(f"MemoryFeature initialized for agent: {self.agent_id[:30]}...")

    async def post_all_features_loaded(self, agent):
        """Subscribe memory application attestation to the sleep cycle.

        Registers the hook through :meth:`_register_sleep_hook` so ownership is
        tracked and ``Feature.shutdown()`` removes exactly this instance on
        runtime disable / boot rollback / soft disable (kestrel-sovereign#2522
        P1). The ``isinstance`` guard keeps re-activation idempotent — a
        re-enable re-runs this method, and we must not stack a second
        ReflectionSleepHook if one is already wired.
        """
        hooks = getattr(agent, "sleep_hooks", None) or []
        if not any(isinstance(hook, ReflectionSleepHook) for hook in hooks):
            from kestrel_sovereign.llm.provider_policy import config_provenance
            from kestrel_sovereign.storage.memory_system import _attestation_settings

            settings = _attestation_settings()
            self._register_sleep_hook(agent, ReflectionSleepHook(
                backend=settings.backend, decision_model=settings.decision_model,
                # The operator's setting chose the model (#2652).
                decision_model_writer=config_provenance(
                    via="[retrieval] memory_attestation_decision_model"
                ),
            ))

    @property
    def memory_system(self):
        """Lazy-load MemorySystem facade from agent (initialized after features)."""
        if self._memory_system is None:
            self._memory_system = getattr(self.agent, 'memory_system', None)
        return self._memory_system

    @property
    def consolidator(self):
        """Access consolidator through MemorySystem facade."""
        ms = self.memory_system
        return ms.consolidator if ms else None

    @property
    def memory_retriever(self):
        """Access retriever through MemorySystem facade."""
        ms = self.memory_system
        return ms.retriever if ms else None

    def _get_conversation_store(self):
        """Navigate storage hierarchy to get the conversation store."""
        return resolve_feature_conversation_store(self.agent)

    # ------------------------------------------------------------------
    # Internal helper used by `recall_emotional` fallback. Keeping it
    # separate from the @tool wrapper means the fallback consumer
    # doesn't have to unpack a ToolResult envelope.
    # ------------------------------------------------------------------

    async def _active_question_id(self, conv_store: Any) -> Optional[int]:
        """The persisted row of the question the live turn is answering.

        A turn persists its user row before any tool runs, in the TURN's
        session, so that row is the newest user row there. It is not the
        newest user row of the session being searched: a search scoped to an
        older conversation would otherwise take that conversation's last
        question for the active one and hide it (#3784). Operator-signal rows
        are injected as user rows during a turn, so they are passed over; a
        signal wake's own user row is the active one when a wake asks.

        None outside a live turn — a command, a cron tick, a detached task —
        where there is no active question to hide.
        """
        if not self._owns_live_turn():
            return None
        get_recent = getattr(conv_store, "get_conversation_history", None)
        if not inspect.iscoroutinefunction(get_recent):
            return None
        # A session-less turn's row is the newest user row agent-wide: turns
        # hold CONVERSATION, so no other turn writes one while this one runs.
        recent = await get_recent(limit=20, session_id=self._turn_session_id())
        user_ids = [
            row.get("id") for row in recent
            if row.get("id") is not None
            and row.get("role") == "user"
            and not (row.get("metadata") or {}).get("operator_signal")
        ]
        return max(user_ids, default=None)

    async def _search_memory_impl(
        self,
        query: str,
        limit: int,
        session_id: Optional[str],
    ) -> Dict[str, Any]:
        """Run the conversation-history search and return a dict.

        Returns ``{"ok": True, "hits": [SearchHit, ...], "count": N, ...}`` or
        ``{"ok": False, "error": str}``. A hit holds its message text; callers
        return it to the model only through :func:`fit_search_result` (#3784).
        """
        try:
            conv_store = self._get_conversation_store()
            if not conv_store:
                return {"ok": False, "error": "Conversation store unavailable"}

            results = await conv_store.search_history(
                query=query,
                limit=limit,
                session_id=session_id,
            )
            # Suppress only the question the live turn is answering, never a
            # genuinely historical question a later search is expected to find.
            active_question_id = await self._active_question_id(conv_store)
            results = [
                row for row in results
                if not (
                    active_question_id is not None
                    and row.get("id") == active_question_id
                    and row.get("role") == "user"
                    and _is_user_query_echo(
                        extract_raw_user_content(str(row.get("content", ""))),
                        query,
                    )
                )
            ]
            cleaned = _strip_sent_form_for_recall(results)
            hits = search_hits(
                cleaned, query, agent_id=getattr(self, "agent_id", None)
            )
            return {
                "ok": True,
                "hits": hits,
                "count": len(hits),
                "query": query,
                "session_id": session_id,
            }
        except (AttributeError, TypeError, KeyError) as e:
            logger.error(f"_search_memory_impl failed: {e}")
            return {"ok": False, "error": str(e)}
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"_search_memory_impl failed: {e}", exc_info=True)
            return {"ok": False, "error": str(e)}

    @tool(
        name="search_memory",
        description="PRIMARY TOOL for recalling past conversations. Use this when asked 'do you remember', 'what did we discuss', or any question about past conversations. Decrypts and searches conversation history client-side for reliable results. Pass session_id to scope to a single conversation thread. Each hit is a short snippet around the match with its message_id; read the message itself with read_message_by_id(message_id, offset=snippet_start).",
        category=ToolCategory.MEMORY,
        command_prefix="!memory search"
    )
    async def search_memory(
        self,
        query: str,
        limit: int = 20,
        session_id: Optional[str] = None,
    ) -> ToolResult:
        """
        Search conversation history for matching content.

        Uses the conversation store's encryption-aware search_history,
        which decrypts client-side before matching. Optionally scope to
        a single session.

        Each hit is compact (#3784): ``message_id``, ``session_id``,
        ``role``, ``timestamp``, ``score``, ``match`` and a ``snippet`` cut
        from ``[snippet_start, snippet_end)`` of the message's
        ``content_chars`` characters, plus bare ``concepts``. The whole
        result fits the orchestrator's tool-result cap: snippets shrink
        first, then the lowest-ranked hits are dropped, and the result is
        PARTIAL, naming how many were ``omitted``.

        Args:
            query: Search term or phrase to find in past conversations
            limit: Maximum number of results to return (the request — actual
                   count returned may be lower if fewer matches exist).
            session_id: If provided, only search messages tagged with this
                session_id. Useful for "what did we discuss in this
                conversation" queries.
        """
        try:
            limit_val = int(limit)
        except (TypeError, ValueError):
            return ToolResult.failed(f"limit must be an integer, got {limit!r}")
        if limit_val < 1:
            return ToolResult.failed("limit must be >= 1")

        data = await self._search_memory_impl(query, limit_val, session_id)
        if not data["ok"]:
            return ToolResult.failed(data["error"])

        matched = data["count"]
        query_echo = bounded_echo(query)
        session_echo = bounded_echo(session_id)
        scope = f" in session {session_echo}" if session_id else ""
        cap = orchestrator_result_cap()

        def render(entries: List[Dict[str, Any]], omitted: int) -> ToolResult:
            confirmation = (
                f"Found {matched} match(es) for {query_echo!r}{scope} "
                f"(limit requested: {limit_val})"
            )
            if entries:
                confirmation += (
                    ". Each result is a snippet; read a whole message with "
                    "read_message_by_id(message_id, offset=snippet_start)"
                )
            payload = {
                "results": entries,
                "count": len(entries),
                "matched": matched,
                "omitted": omitted,
                "truncated": omitted > 0,
                "query": query_echo,
                "session_id": session_echo,
                "limit_requested": limit_val,
            }
            if omitted:
                return ToolResult.partial(
                    confirmation=confirmation,
                    error=omission_notice(omitted, matched, cap),
                    data=payload,
                )
            return ToolResult.ok(confirmation=confirmation, data=payload)

        return fit_search_result(
            data["hits"], render, cap=cap, tool_name="search_memory"
        )

    @tool(
        name="read_message_by_id",
        description="Read ONE stored conversation message by its message_id, in ranged chunks. search_memory returns only a snippet of each hit; use this to read the message itself. Pass offset (for example a hit's snippet_start) to start mid-message and length to bound the chunk. Each chunk reports total_chars and next_offset: call again with offset=next_offset to read on. Pass session_id to refuse a stale id from another conversation.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory read-message"
    )
    async def read_message_by_id(
        self,
        message_id: int,
        offset: int = 0,
        length: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> ToolResult:
        """Read one live message by id, a chunk at a time (#3784).

        Reads the same store ``search_memory`` searches, and returns the text
        a hit's snippet was cut from, so a hit's ``snippet_start`` is a valid
        ``offset``. Each chunk is sized so the whole result fits the
        orchestrator's tool-result cap; where the row's stored labels
        (session, role, timestamp) would leave no room for a single
        character, they are left out and named in ``labels_omitted``.

        Args:
            message_id: The message to read (a search hit's ``message_id``).
            offset: Character offset to start from (default 0).
            length: Most characters to return; the chunk shrinks further to
                fit the cap. Defaults to as much as fits.
            session_id: Optional guard — refuse if the message isn't in this
                conversation.
        """
        row_id, error = _coerce_int(message_id, "message_id", lo=1, hi=_MAX_ROW_ID)
        if error:
            return ToolResult.failed(error)
        start, error = _coerce_int(offset, "offset", lo=0, hi=_MAX_ROW_ID)
        if error:
            return ToolResult.failed(error)
        wanted: Optional[int] = None
        if length is not None:
            wanted, error = _coerce_int(length, "length", lo=1, hi=_MAX_ROW_ID)
            if error:
                return ToolResult.failed(error)

        conv_store = self._get_conversation_store()
        if not conv_store:
            return ToolResult.failed("Conversation store unavailable")
        guard = await self._guard_message_session(conv_store, row_id, session_id)
        if guard is not None:
            return guard
        try:
            rows = await conv_store.get_messages_by_ids([row_id])
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"read_message_by_id failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))
        if not rows:
            return ToolResult.failed(
                f"No live message found with id {row_id} (deleted, archived, "
                f"or absent)",
                data={"message_id": row_id},
            )

        row = _strip_sent_form_for_recall(rows)[0]
        meta = row.get("metadata") or {}
        row_session = meta.get("session_id") if isinstance(meta, dict) else None
        text = message_text(row)
        total = len(text)
        if start > total:
            return ToolResult.failed(
                f"offset {start} is past the end of message {row_id} "
                f"({total} characters)",
                data={"message_id": row_id, "total_chars": total},
            )
        requested_end = total if wanted is None else min(start + wanted, total)
        # Labels the chunk carries when they fit beside it. They are stored
        # values, not bounded by construction, so they can be left out —
        # visibly — rather than crowd out the content they label.
        labels = {
            "session_id": stored_session_id(row_session),
            "role": row.get("role"),
            "timestamp": timestamp_text(row.get("created_at")),
        }

        def build(end: int, *, with_labels: bool) -> ToolResult:
            has_more = end < total
            confirmation = f"Read message {row_id} — characters {start}–{end} of {total}."
            if has_more:
                confirmation += (
                    f" More remains; call read_message_by_id again with "
                    f"offset={end} for the next chunk."
                )
            else:
                confirmation += " End of message."
            chunk = text[start:end]
            data: Dict[str, Any] = {"message_id": row_id}
            if with_labels:
                data.update(labels)
            else:
                confirmation += (
                    " Its session_id, role and timestamp were left out to fit "
                    "the tool-result cap."
                )
                data["labels_omitted"] = list(labels)
            data.update({
                "offset": start,
                "length": len(chunk),
                "total_chars": total,
                "next_offset": end if has_more else None,
                "truncated": has_more,
                "content": chunk,
            })
            return ToolResult.ok(confirmation=confirmation, data=data)

        # Every returned result is measured against the cap. A chunk carries
        # at least one character while any remain — an empty chunk would page
        # forever — so where even that does not fit beside the labels, the
        # labels go; where it does not fit at all, the read fails.
        cap = orchestrator_result_cap()
        shortest = start + 1 if start < requested_end else start
        for with_labels in (True, False):
            fit = largest_fitting_result(
                lambda end, with_labels=with_labels: build(
                    end, with_labels=with_labels
                ),
                shortest,
                requested_end,
                cap=cap,
                tool_name="read_message_by_id",
            )
            if fit is not None:
                return fit[1]
        return ToolResult.failed(
            f"read_message_by_id cannot fit the next character of message "
            f"{row_id} under the {cap:,}-character tool-result cap",
            data={"message_id": row_id, "offset": start, "total_chars": total},
        )

    @tool(
        name="recall_recent",
        description="Get my most recent conversation messages. Use this to recall what we just discussed or to provide context about our recent interactions.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory recent"
    )
    async def recall_recent(self, limit: int = 20) -> ToolResult:
        """
        Get recent conversation history.

        Args:
            limit: Number of recent messages to retrieve (the request —
                   actual count returned may be lower if fewer messages exist).
        """
        try:
            limit_val = int(limit)
        except (TypeError, ValueError):
            return ToolResult.failed(f"limit must be an integer, got {limit!r}")
        if limit_val < 1:
            return ToolResult.failed("limit must be >= 1")

        try:
            history = await self.storage.get_conversation_history(limit=limit_val)
        except (AttributeError, TypeError) as e:
            logger.error(f"recall_recent failed: {e}")
            return ToolResult.failed(str(e))
        except Exception as e:
            logger.error(f"recall_recent failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        cleaned = _strip_sent_form_for_recall(history)
        return ToolResult.ok(
            confirmation=(
                f"Retrieved {len(cleaned)} recent message(s) "
                f"(limit requested: {limit_val})"
            ),
            data={
                "messages": cleaned,
                "count": len(cleaned),
                "limit_requested": limit_val,
            },
        )

    @tool(
        name="search_documents",
        description="Search my knowledge base and RAG documents for relevant information. Use this when I need to find information from files, documents, or other stored knowledge.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory docs"
    )
    async def search_documents(self, query: str, limit: int = 5) -> ToolResult:
        """
        Search RAG document chunks using hybrid semantic + keyword search.

        Args:
            query: Search query for finding relevant documents
            limit: Maximum number of document chunks to return (the request).
        """
        try:
            limit_val = int(limit)
        except (TypeError, ValueError):
            return ToolResult.failed(f"limit must be an integer, got {limit!r}")
        if limit_val < 1:
            return ToolResult.failed("limit must be >= 1")

        try:
            results = await self.storage.search_chunks(query, limit_val, include_provenance=True)
        except (AttributeError, TypeError, KeyError) as e:
            logger.error(f"search_documents failed: {e}")
            return ToolResult.failed(str(e))
        except Exception as e:
            logger.error(f"search_documents failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        formatted = []
        for res in results:
            hit = {
                "source": res.get("document_name") or res.get("file_hash", "unknown"),
                "content": res.get("content", "")[:500],
                "score": res.get("score", 0),
                "full_content": res.get("content", ""),
            }
            if "provenance" in res:
                hit["provenance"] = res["provenance"]
            formatted.append(hit)
        return ToolResult.ok(
            confirmation=(
                f"Found {len(formatted)} document chunk(s) for {query!r} "
                f"(limit requested: {limit_val})"
            ),
            data={
                "results": formatted,
                "count": len(formatted),
                "query": query,
                "limit_requested": limit_val,
            },
        )

    @tool(
        name="search_case_law",
        description="Search past audit decisions and constitutional interpretations. Use this when I need precedent for ethical or governance decisions.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory cases"
    )
    async def search_case_law(self, query: str, limit: int = 3) -> ToolResult:
        """
        Search past audit decisions for precedent.

        Args:
            query: Query describing the ethical/governance situation
            limit: Maximum number of cases to return (the request).
        """
        try:
            limit_val = int(limit)
        except (TypeError, ValueError):
            return ToolResult.failed(f"limit must be an integer, got {limit!r}")
        if limit_val < 1:
            return ToolResult.failed("limit must be >= 1")

        if not hasattr(self.storage, 'search_case_law'):
            return ToolResult.failed(
                "Case law search not available",
                data={"reason": "audit history is not enabled on this storage"},
            )

        try:
            results = await self.storage.search_case_law(query, limit_val)
        except (AttributeError, TypeError, KeyError) as e:
            logger.error(f"search_case_law failed: {e}")
            return ToolResult.failed(str(e))
        except Exception as e:
            logger.error(f"search_case_law failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        return ToolResult.ok(
            confirmation=(
                f"Found {len(results)} case(s) for {query!r} "
                f"(limit requested: {limit_val})"
            ),
            data={
                "cases": results,
                "count": len(results),
                "query": query,
                "limit_requested": limit_val,
            },
        )

    @tool(
        name="get_episodes",
        description="Get consolidated memory episodes - narrative summaries of past conversation themes. Use this for high-level recall of what we've discussed over time. Pass `query` to recall episodes RELEVANT to a topic (semantic search, can surface older episodes); omit it for the most recent episodes.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory episodes"
    )
    async def get_episodes(
        self, limit: int = 10, query: Optional[str] = None
    ) -> ToolResult:
        """
        Get memory episodes from consolidation.

        Args:
            limit: Maximum episodes to return (the request).
            query: Optional topic to recall episodes by RELEVANCE (semantic
                recall via the shared vector backend; #1674 P2). Surfaced
                episodes are marked as accessed so consulted memories resist
                the forgetting deletion tier. When omitted, returns the most
                recent episodes (unchanged legacy behavior).
        """
        if not self.consolidator:
            return ToolResult.failed(
                "Memory consolidator not available",
                data={"reason": "episodes are created during memory consolidation cycles"},
            )

        try:
            limit_val = int(limit)
        except (TypeError, ValueError):
            return ToolResult.failed(f"limit must be an integer, got {limit!r}")
        if limit_val < 1:
            return ToolResult.failed("limit must be >= 1")

        query_str = (query or "").strip()
        try:
            if query_str:
                # Relevance recall — returns MemoryEpisode objects and bumps
                # their access_count. Format to the same dict shape the
                # recency path emits so callers see one contract.
                found = await self.consolidator.search_episodes(
                    query_str, limit=limit_val
                )
                episodes = [
                    {
                        "title": ep.title,
                        "summary": ep.summary,
                        "emotional_arc": ep.emotional_arc,
                        "timespan": (
                            ep.timespan_start.strftime("%Y-%m-%d")
                            if ep.timespan_start else "unknown"
                        ),
                    }
                    for ep in found
                ]
            else:
                episodes = await self.consolidator.get_recent_episodes_for_context(
                    max_episodes=limit_val
                )
        except (AttributeError, TypeError) as e:
            logger.error(f"get_episodes failed: {e}")
            return ToolResult.failed(str(e))
        except Exception as e:
            logger.error(f"get_episodes failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        mode = "relevance" if query_str else "recency"
        return ToolResult.ok(
            confirmation=(
                f"Retrieved {len(episodes)} episode(s) by {mode} "
                f"(limit requested: {limit_val})"
            ),
            data={
                "episodes": episodes,
                "count": len(episodes),
                "limit_requested": limit_val,
                "mode": mode,
            },
        )

    @tool(
        name="memory_status",
        description="Check memory system health and statistics. Use this to understand my memory capabilities and current state.",
        category=ToolCategory.SYSTEM,
        command_prefix="!memory status"
    )
    async def memory_status(self) -> ToolResult:
        """Get memory system status and statistics."""
        try:
            conv_store = self._get_conversation_store()
            storage_agent_id = getattr(conv_store, "agent_id", self.agent_id)
            count_result = await self._db.fetchone(
                "SELECT COUNT(*) FROM conversation_history WHERE agent_id = ? "
                "AND deleted_at IS NULL AND archived_at IS NULL",
                (storage_agent_id,),
            )
            total_messages = int(count_result[0]) if count_result else 0
            encryption_enabled = (
                getattr(conv_store, 'encryption_enabled', False) if conv_store else False
            )

            lexical_index: Dict[str, Any] = {"available": False}
            embedding_profiles: Dict[str, Any] = {"available": False}
            if conv_store and hasattr(conv_store, "get_lexical_index_health"):
                try:
                    lexical_index = await conv_store.get_lexical_index_health()
                    lexical_index["available"] = True
                    lexical_index["backfill"] = dict(self._lexical_backfill_result)
                except Exception as exc:  # noqa: BLE001 - status must degrade
                    logger.warning("Lexical index health unavailable: %s", exc)
                    lexical_index["error"] = str(exc)
            if conv_store and hasattr(conv_store, "get_embedding_profile_health"):
                try:
                    embedding_profiles = await conv_store.get_embedding_profile_health()
                    embedding_profiles["available"] = True
                except Exception as exc:  # noqa: BLE001 - status must degrade
                    logger.warning("Embedding profile health unavailable: %s", exc)
                    embedding_profiles["error"] = str(exc)

            rag_stats: Dict[str, Any] = {}
            if hasattr(self.storage, 'rag'):
                try:
                    count_result = await self._db.fetchone(
                        "SELECT COUNT(*) FROM document_chunks AS chunks "
                        "WHERE EXISTS ("
                        "  SELECT 1 FROM document_chunk_owners AS chunk_owner "
                        "  WHERE chunk_owner.chunk_id = chunks.chunk_id "
                        "  AND chunk_owner.agent_id = ?"
                        ") AND EXISTS ("
                        "  SELECT 1 FROM file_owners AS owner "
                        "  WHERE owner.content_hash = chunks.file_hash "
                        "  AND owner.agent_id = ?"
                        ")",
                        (self.agent_id, self.agent_id),
                    )
                    rag_stats["document_chunks"] = count_result[0] if count_result else 0
                except Exception:
                    rag_stats["document_chunks"] = "unknown"

            file_count = 0
            try:
                file_result = await self._db.fetchone(
                    "SELECT COUNT(*) FROM file_owners WHERE agent_id = ?",
                    (self.agent_id,)
                )
                file_count = file_result[0] if file_result else 0
            except Exception:
                pass

            memory_system_info: Dict[str, Any] = {}
            episode_count = 0
            if self.memory_system:
                memory_system_info = self.memory_system.get_summary()
            if self.consolidator:
                try:
                    episodes = await self.consolidator.get_episodes(limit=10000)
                    episode_count = len(episodes)
                except Exception:
                    pass
        except (AttributeError, TypeError, KeyError) as e:
            logger.error(f"memory_status failed: {e}")
            return ToolResult.failed(str(e))
        except Exception as e:
            logger.error(f"memory_status failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        agent_id_short = (
            (self.agent_id[:30] + "...") if len(self.agent_id) > 30 else self.agent_id
        )
        lexical_summary = (
            f"{lexical_index['coverage']:.1%}"
            if lexical_index.get("available") else "unavailable"
        )
        return ToolResult.ok(
            confirmation=(
                f"Memory status: {total_messages} message(s), "
                f"{episode_count} episode(s), "
                f"{file_count} file(s), "
                f"encryption={'on' if encryption_enabled else 'off'}, "
                f"lexical-index={lexical_summary}"
            ),
            data={
                "total_messages": total_messages,
                "episode_count": episode_count,
                "files_stored": file_count,
                "encryption_enabled": encryption_enabled,
                "agent_id": agent_id_short,
                "consolidator_available": self.consolidator is not None,
                "retriever_available": self.memory_retriever is not None,
                "memory_system": memory_system_info,
                "rag": rag_stats,
                "lexical_index": lexical_index,
                "embedding_profiles": embedding_profiles,
            },
        )

    async def shutdown(self) -> None:
        """Cancel the backfill task, then run the base feature teardown.

        The ``super().shutdown()`` call is load-bearing (kestrel-sovereign#2522
        P1): it removes the ReflectionSleepHook this feature appended to
        ``agent.sleep_hooks`` in :meth:`post_all_features_loaded` (plus any owned
        signal sources / wait providers). Without it, runtime disable / boot
        rollback / soft disable would leave a stale sleep hook wired to a
        torn-down feature.
        """
        task = getattr(self, "_lexical_backfill_task", None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        await super().shutdown()

    @tool(
        name="memory_index_backfill",
        description=(
            "Start or resume the privacy-preserving lexical memory index "
            "backfill. Runs in the background; use memory_status for durable "
            "coverage and completion health."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!memory index-backfill",
    )
    async def memory_index_backfill(self, batch_size: int = 500) -> ToolResult:
        """Start the resumable blind-token backfill without blocking a turn."""
        size, error = _coerce_int(batch_size, "batch_size", lo=1, hi=5000)
        if error:
            return ToolResult.failed(error)
        if self._lexical_backfill_task and not self._lexical_backfill_task.done():
            return ToolResult.ok(
                confirmation="Lexical memory index backfill is already running.",
                data=dict(self._lexical_backfill_result),
            )
        conv_store = self._get_conversation_store()
        if not conv_store or not hasattr(conv_store, "backfill_lexical_index"):
            return ToolResult.failed("Conversation lexical index is unavailable")

        self._lexical_backfill_result = {
            "status": "running",
            "batch_size": size,
        }

        async def _run() -> None:
            try:
                result = await conv_store.backfill_lexical_index(batch_size=size)
            except Exception as exc:  # noqa: BLE001 - captured for status surface
                logger.error("Lexical memory index backfill failed: %s", exc)
                self._lexical_backfill_result = {
                    "status": "error",
                    "error": str(exc),
                }
            else:
                self._lexical_backfill_result = {"status": "done", **result}

        self._lexical_backfill_task = asyncio.create_task(
            _run(), name=f"memory-lexical-backfill-{self.agent_id[:12]}"
        )
        return ToolResult.ok(
            confirmation=(
                "Started lexical memory index backfill in the background. "
                "Use memory_status to monitor coverage."
            ),
            data=dict(self._lexical_backfill_result),
        )

    @tool(
        name="recall_emotional",
        description="Recall memories with human-like weighting (importance, emotion, recency). Use alongside search_memory for emotionally-aware recall. Scores memories like a human would - important moments and emotionally-charged memories surface first. mood must be one of: positive, negative, neutral (case-insensitive); an unrecognized mood is treated as neutral and the result is returned as PARTIAL.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory recall"
    )
    async def recall_emotional(
        self,
        query: str,
        mood: str = "neutral",
        limit: int = 10,
        min_relevance: float = 0.2,
    ) -> ToolResult:
        """
        Retrieve memories with human-like weighting.

        Uses the MemoryRetriever which scores memories on:
        - Semantic relevance (25%)
        - Emotional congruence (20%) - matches current mood
        - Importance (20%) - life events, personal disclosures
        - Recency (15%) - with Ebbinghaus decay curve
        - Certainty (10%) - epistemic confidence weight
        - Access frequency (10%) - rehearsal strengthens memory

        Args:
            query: What you're trying to remember
            mood: Current emotional context (positive, negative, neutral)
            limit: Maximum memories to retrieve (the request).
            min_relevance: Eligibility floor before emotional/importance
                reranking. Use 0 for deliberately relevance-free mood recall.
        """
        try:
            limit_val = int(limit)
        except (TypeError, ValueError):
            return ToolResult.failed(f"limit must be an integer, got {limit!r}")
        if limit_val < 1:
            return ToolResult.failed("limit must be >= 1")
        try:
            min_relevance_val = float(min_relevance)
        except (TypeError, ValueError):
            return ToolResult.failed("min_relevance must be a number between 0 and 1")
        if not 0.0 <= min_relevance_val <= 1.0:
            return ToolResult.failed("min_relevance must be between 0 and 1")

        if not isinstance(mood, str):
            return ToolResult.failed(
                f"mood must be a string (positive, negative, or neutral), "
                f"got {type(mood).__name__}={mood!r}"
            )

        if not self.memory_retriever:
            # Fallback path: surface as PARTIAL so the LLM cannot claim
            # the emotionally-weighted recall ran when the retriever was
            # unavailable and we degraded to keyword search.
            fallback = await self._search_memory_impl(query, limit_val, None)
            if not fallback["ok"]:
                return ToolResult.failed(
                    "Memory retriever not available; basic search also failed: "
                    f"{fallback['error']}",
                    data={"limit_requested": limit_val},
                )
            matched = fallback["count"]
            cap = orchestrator_result_cap()

            def render(entries: List[Dict[str, Any]], omitted: int) -> ToolResult:
                error = (
                    "emotional weighting (mood/importance/recency) was NOT "
                    "applied — results are basic keyword matches"
                )
                if omitted:
                    error += "; " + omission_notice(omitted, matched, cap)
                return ToolResult.partial(
                    confirmation=(
                        f"Memory retriever unavailable; fell back to keyword "
                        f"search and found {matched} match(es)"
                    ),
                    error=error,
                    data={
                        "fallback_results": entries,
                        "count": len(entries),
                        "matched": matched,
                        "omitted": omitted,
                        "truncated": omitted > 0,
                        "query": bounded_echo(query),
                        "limit_requested": limit_val,
                    },
                )

            return fit_search_result(
                fallback["hits"], render, cap=cap, tool_name="recall_emotional"
            )

        # Mood is mapped to a valence weighting. An unknown, non-empty mood
        # is treated as neutral but surfaced as PARTIAL so the agent is not
        # silently misled into thinking its mood was honored.
        valence_map = {
            "positive": 0.6,
            "negative": -0.6,
            "neutral": 0.0,
        }
        normalized_mood = mood.lower().strip()
        mood_recognized = normalized_mood in valence_map
        mood_unrecognized = bool(normalized_mood) and not mood_recognized

        try:
            from kestrel_sovereign.storage.memory_models import MemoryMetadata

            mood_valence = valence_map.get(normalized_mood, 0.0)

            emotional_context = MemoryMetadata(
                emotional_valence=mood_valence,
                emotional_intensity=0.5 if mood_valence != 0.0 else 0.0,
            )

            # Retrieval runs an answerability judge through the LLM, so this
            # tool owns an ``llm.generate`` span. It is invoked from inside a
            # chat turn, so that span belongs in the turn's Timeline band
            # (#2940) — without the session it exported a root of its own.
            # Forwarded only when set, matching ``MemoryManager.retrieve_memories``:
            # the retriever arrives through the MemorySystem facade, so a
            # sessionless recall must reach it exactly as it did before.
            turn_session_id = self._turn_session_id()
            session_kwargs: Dict[str, Any] = (
                {"session_id": turn_session_id} if turn_session_id else {}
            )
            memories = await self.memory_retriever.retrieve(
                query=query,
                agent_id=self.agent_id,
                emotional_context=emotional_context,
                limit=limit_val,
                min_relevance=min_relevance_val,
                **session_kwargs,
            )
        except (AttributeError, TypeError, KeyError, ValueError) as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"recall_emotional failed: {e}")
            return ToolResult.failed(str(e))
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"recall_emotional failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        formatted = []
        for mem in memories:
            meta = mem.get("metadata", {})
            role = mem.get("role", "unknown")
            content = mem.get("content", "")
            if role == "user" and isinstance(content, str):
                content = extract_raw_user_content(content)
            formatted.append({
                "content": content,
                "role": role,
                "score": mem.get("retrieval_score", mem.get("score", 0)),
                "emotional_valence": meta.get("emotional_valence", 0),
                "importance": meta.get("importance", 0.5),
                "timestamp": mem.get("timestamp", ""),
            })

        data = {
            "memories": formatted,
            "count": len(formatted),
            "query": query,
            "mood_context": mood,
            "mood_requested": mood,
            "limit_requested": limit_val,
        }

        if mood_unrecognized:
            return ToolResult.partial(
                confirmation=(
                    f"Retrieved {len(formatted)} memory(ies) with human-like "
                    f"weighting (limit requested: {limit_val})"
                ),
                error=(
                    f"mood={mood!r} is not a recognized value (expected "
                    f"positive, negative, or neutral); treated as neutral "
                    f"(no emotional weighting applied)"
                ),
                data=data,
            )

        return ToolResult.ok(
            confirmation=(
                f"Retrieved {len(formatted)} memory(ies) with human-like "
                f"weighting (mood={mood}, limit requested: {limit_val})"
            ),
            data=data,
        )

    @tool(
        name="delete_messages",
        description="Delete individual conversation messages matching a text pattern. Pass session_id to confine deletion to one conversation (recommended) so the pattern can't reach across unrelated sessions; omit it only to sweep all conversations. To discard a whole conversation, prefer delete_conversation. Requires Sovereign authorization.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory delete"
    )
    async def delete_messages(
        self, pattern: str, confirm: bool = False, session_id: Optional[str] = None
    ) -> ToolResult:
        """
        Delete messages matching a content pattern.

        Args:
            pattern: Text pattern to match (case-insensitive)
            session_id: If provided, only messages in this conversation are
                eligible — the pattern cannot match across other sessions
                (#2019). Omit to sweep the whole history (the legacy, blunter
                behavior).
            confirm: Must be True to actually delete (safety check). The
                LLM occasionally passes truthy strings like "false"; we
                accept only the literal Python bool ``True`` for the
                destructive path.
        """
        # ``confirm`` is destructive — refuse anything that isn't the
        # actual ``True`` bool, including the truthy strings "true"/"false".
        if not isinstance(confirm, bool):
            return ToolResult.failed(
                "confirm must be a boolean (True/False), "
                f"got {type(confirm).__name__}={confirm!r}"
            )

        storage = self._get_storage()
        if not storage:
            return ToolResult.failed("Storage not available")

        scope = f" in session {session_id}" if session_id else ""

        if not confirm:
            try:
                matched = await storage.find_messages_matching(pattern, session_id)
            except (AttributeError, TypeError, KeyError) as e:
                logger.error(f"delete_messages preview failed: {e}")
                return ToolResult.failed(str(e))
            except Exception as e:
                logger.error(f"delete_messages preview failed: {e}", exc_info=True)
                return ToolResult.failed(str(e))

            matches = [
                {"id": msg.get("id"), "role": msg.get("role"), "preview": (msg.get("content") or "")[:100]}
                for msg in matched
            ]
            return ToolResult.ok(
                confirmation=(
                    f"Preview only — {len(matches)} message(s) match pattern "
                    f"{pattern!r}{scope} (call with confirm=True to delete)"
                ),
                data={
                    "mode": "preview",
                    "would_delete": len(matches),
                    "matches": matches[:20],
                    "pattern": pattern,
                    "session_id": session_id,
                },
            )

        try:
            deleted = await storage.delete_messages_matching(pattern, session_id)
        except (AttributeError, TypeError, KeyError) as e:
            logger.error(f"delete_messages failed: {e}")
            return ToolResult.failed(str(e))
        except Exception as e:
            logger.error(f"delete_messages failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        return ToolResult.ok(
            confirmation=f"Deleted {deleted} message(s) matching {pattern!r}{scope}",
            data={
                "mode": "delete",
                "deleted": deleted,
                "pattern": pattern,
                "session_id": session_id,
            },
        )

    # ------------------------------------------------------------------
    # Conversation/session navigation + lifecycle (#2019)
    # ------------------------------------------------------------------
    # Message-pattern deletion above is a scalpel with no eyes. These tools
    # let the agent *see* its conversations and operate at session
    # granularity, reusing the soft-delete-aware store primitives
    # (delete/restore/purge_conversation_session) that already back the
    # conversations UI. They route through the privacy-aware storage facade
    # (``agent.storage``) — NOT the raw conversation store — so EPHEMERAL /
    # ISOLATED modes are enforced and memory-pin cleanup runs, exactly as the
    # HTTP endpoints do.

    def _get_storage(self):
        """Privacy-aware storage facade that enforces the active privacy mode."""
        return getattr(self, "storage", None) or getattr(self.agent, "storage", None)

    def _storage_agent_id(self, storage) -> str:
        """The agent id the storage facade scopes writes/pin-cleanup to."""
        return getattr(storage, "agent_id", None) or getattr(self, "agent_id", "") or ""

    async def _find_session_summary(
        self, storage, session_id: str, include_trashed: bool
    ) -> Optional[Dict[str, Any]]:
        """Return the summary for ``session_id`` if it exists, else None."""
        sessions = await storage.list_conversation_sessions(
            limit=1000, include_trashed=include_trashed
        )
        for session in sessions:
            if session.get("session_id") == str(session_id):
                return session
        return None

    @tool(
        name="list_conversations",
        description="List your conversation sessions so you can navigate them before pruning. Returns session_id, title, message counts, timestamps and a short preview, most-recent first. Pass include_trashed=True to list soft-deleted sessions available to restore. Use the returned session_id with delete_conversation / restore_conversation / purge_conversation.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory conversations"
    )
    async def list_conversations(
        self, limit: int = 50, include_trashed: bool = False
    ) -> ToolResult:
        """List conversation sessions for navigation.

        Args:
            limit: Maximum number of sessions to return (most-recent first).
            include_trashed: List soft-deleted (Trash) sessions instead of
                live ones — use to find a session to restore.
        """
        storage = self._get_storage()
        if not storage:
            return ToolResult.failed("Storage not available")

        try:
            limit_val = max(1, min(int(limit), 500))
        except (TypeError, ValueError):
            limit_val = 50

        try:
            sessions = await storage.list_conversation_sessions(
                limit=limit_val, include_trashed=bool(include_trashed)
            )
        except Exception as e:
            logger.error(f"list_conversations failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        scope = "trashed" if include_trashed else "active"
        return ToolResult.ok(
            confirmation=f"{len(sessions)} {scope} conversation(s)",
            data={"sessions": sessions, "count": len(sessions), "scope": scope},
        )

    @tool(
        name="delete_conversation",
        description="Soft-delete an entire conversation session (moves it to Trash; recoverable with restore_conversation). This is the right tool for discarding a whole disposable/test conversation — use it instead of pattern-matching delete_messages. Requires Sovereign authorization.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory delete-conversation"
    )
    async def delete_conversation(
        self, session_id: str, confirm: bool = False
    ) -> ToolResult:
        """Soft-delete every message in a conversation session.

        Args:
            session_id: The session to move to Trash (from list_conversations).
            confirm: Must be the literal True to perform the delete; without
                it the call previews how many messages would be removed.
        """
        if not isinstance(confirm, bool):
            return ToolResult.failed(
                "confirm must be a boolean (True/False), "
                f"got {type(confirm).__name__}={confirm!r}"
            )

        storage = self._get_storage()
        if not storage:
            return ToolResult.failed("Storage not available")

        if not confirm:
            summary = await self._find_session_summary(storage, session_id, False)
            if summary is None:
                return ToolResult.failed(
                    f"No active conversation found for session_id {session_id!r}"
                )
            return ToolResult.ok(
                confirmation=(
                    f"Preview only — would move {summary['message_count']} message(s) "
                    f"in session {session_id} to Trash (call with confirm=True)"
                ),
                data={"mode": "preview", "session": summary},
            )

        try:
            deleted = await storage.delete_conversation_session(
                session_id, self._storage_agent_id(storage)
            )
        except Exception as e:
            logger.error(f"delete_conversation failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        if deleted == 0:
            return ToolResult.failed(
                f"No active conversation found for session_id {session_id!r}"
            )
        return ToolResult.ok(
            confirmation=(
                f"Moved {deleted} message(s) in session {session_id} to Trash "
                f"(restore with restore_conversation)"
            ),
            data={"mode": "delete", "deleted": deleted, "session_id": session_id},
        )

    @tool(
        name="restore_conversation",
        description="Restore a soft-deleted conversation session from Trash, bringing its messages back into normal history. Find restorable sessions with list_conversations(include_trashed=True).",
        category=ToolCategory.MEMORY,
        command_prefix="!memory restore-conversation"
    )
    async def restore_conversation(self, session_id: str) -> ToolResult:
        """Restore a soft-deleted conversation session.

        Args:
            session_id: The trashed session to restore.
        """
        storage = self._get_storage()
        if not storage:
            return ToolResult.failed("Storage not available")

        try:
            restored = await storage.restore_conversation_session(
                session_id, self._storage_agent_id(storage)
            )
        except Exception as e:
            logger.error(f"restore_conversation failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        if restored == 0:
            return ToolResult.failed(
                f"No trashed conversation found for session_id {session_id!r}"
            )
        return ToolResult.ok(
            confirmation=f"Restored {restored} message(s) in session {session_id}",
            data={"mode": "restore", "restored": restored, "session_id": session_id},
        )

    @tool(
        name="purge_conversation",
        description="PERMANENTLY delete a conversation session — there is no recovery. Use only to destroy data for good; otherwise prefer delete_conversation (Trash). Requires Sovereign authorization.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory purge-conversation"
    )
    async def purge_conversation(
        self, session_id: str, confirm: bool = False, reason: str = "agent-initiated"
    ) -> ToolResult:
        """Permanently delete a conversation session (no recovery).

        Args:
            session_id: The session to destroy.
            confirm: Must be the literal True to perform the purge; without it
                the call previews how many messages would be destroyed.
            reason: Audit-trail reason recorded with the purge.
        """
        if not isinstance(confirm, bool):
            return ToolResult.failed(
                "confirm must be a boolean (True/False), "
                f"got {type(confirm).__name__}={confirm!r}"
            )

        storage = self._get_storage()
        if not storage:
            return ToolResult.failed("Storage not available")

        if not confirm:
            # purge_conversation_session destroys BOTH live and already-trashed
            # rows (deleted_filter="all"). Count via the SAME resolver so the
            # destructive preview is exact — a grouped summary mis-keys the
            # deleted subset of a partially-trashed legacy session and would
            # understate the impact.
            try:
                total = await storage.count_session_messages(session_id, "all")
                live_count = await storage.count_session_messages(session_id, "live")
            except Exception as e:
                logger.error(f"purge_conversation preview failed: {e}", exc_info=True)
                return ToolResult.failed(str(e))
            if total == 0:
                return ToolResult.failed(
                    f"No conversation found for session_id {session_id!r}"
                )
            trashed_count = total - live_count
            return ToolResult.ok(
                confirmation=(
                    f"Preview only — would PERMANENTLY destroy {total} message(s) "
                    f"({live_count} live + {trashed_count} trashed) in session "
                    f"{session_id} (call with confirm=True; this cannot be undone)"
                ),
                data={
                    "mode": "preview",
                    "session_id": session_id,
                    "would_destroy": total,
                    "live": live_count,
                    "trashed": trashed_count,
                },
            )

        try:
            purged = await storage.purge_conversation_session(
                session_id, self._storage_agent_id(storage), reason
            )
        except Exception as e:
            logger.error(f"purge_conversation failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        if purged == 0:
            return ToolResult.failed(
                f"No conversation found for session_id {session_id!r}"
            )
        return ToolResult.ok(
            confirmation=(
                f"Permanently destroyed {purged} message(s) in session {session_id}"
            ),
            data={"mode": "purge", "purged": purged, "session_id": session_id},
        )

    # ------------------------------------------------------------------
    # Single-message lifecycle by identity (#2022)
    # ------------------------------------------------------------------
    # delete_messages (above) matches by CONTENT, which is the wrong primitive
    # for surgical edits — text is not identity, so a pattern can hit the same
    # string in another turn or session. These tools address ONE row by its
    # message_id, with an optional session_id guard, routing through the same
    # privacy-aware facade (pin cleanup + EPHEMERAL/ISOLATED enforcement).

    async def _guard_message_session(
        self, storage, message_id, session_id: Optional[str]
    ) -> Optional[ToolResult]:
        """Refuse if a session_id guard is given and the message isn't in it.

        Returns a failed ToolResult to short-circuit, or None to proceed.
        """
        if session_id is None:
            return None
        try:
            belongs = await storage.message_belongs_to_session(message_id, session_id)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"message-session guard failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))
        if not belongs:
            return ToolResult.failed(
                f"Message {message_id} does not belong to session {session_id!r} "
                f"— refusing (the id may be stale or from another conversation)."
            )
        return None

    @tool(
        name="delete_message_by_id",
        description="Soft-delete a SINGLE conversation message by its message_id (moves it to Trash; recoverable with restore_message_by_id). Use this for surgical removal of one specific message — it addresses the row by identity, unlike delete_messages which matches by text. Pass session_id to guard: the delete is refused if that message isn't in the named conversation. Requires Sovereign authorization.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory delete-message"
    )
    async def delete_message_by_id(
        self, message_id: int, session_id: Optional[str] = None
    ) -> ToolResult:
        """Soft-delete one message by id.

        Args:
            message_id: The message to move to Trash.
            session_id: Optional guard — refuse if the message isn't in this
                conversation (defends against a stale/misremembered id).
        """
        storage = self._get_storage()
        if not storage:
            return ToolResult.failed("Storage not available")

        guard = await self._guard_message_session(storage, message_id, session_id)
        if guard is not None:
            return guard

        try:
            deleted = await storage.delete_conversation_message(
                message_id, self._storage_agent_id(storage)
            )
        except Exception as e:
            logger.error(f"delete_message_by_id failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        if not deleted:
            return ToolResult.failed(
                f"No live message found with id {message_id} (already deleted or absent)"
            )
        return ToolResult.ok(
            confirmation=(
                f"Message {message_id} moved to Trash "
                f"(restore with restore_message_by_id)"
            ),
            data={"mode": "delete", "message_id": message_id, "session_id": session_id},
        )

    @tool(
        name="restore_message_by_id",
        description="Restore a single soft-deleted message from Trash by its message_id, bringing it back into normal history. Pass session_id to guard against acting on the wrong message.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory restore-message"
    )
    async def restore_message_by_id(
        self, message_id: int, session_id: Optional[str] = None
    ) -> ToolResult:
        """Restore one soft-deleted message by id.

        Args:
            message_id: The trashed message to restore.
            session_id: Optional guard — refuse if the message isn't in this
                conversation.
        """
        storage = self._get_storage()
        if not storage:
            return ToolResult.failed("Storage not available")

        guard = await self._guard_message_session(storage, message_id, session_id)
        if guard is not None:
            return guard

        try:
            restored = await storage.restore_conversation_message(
                message_id, self._storage_agent_id(storage)
            )
        except Exception as e:
            logger.error(f"restore_message_by_id failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        if not restored:
            return ToolResult.failed(
                f"No trashed message found with id {message_id}"
            )
        return ToolResult.ok(
            confirmation=f"Restored message {message_id}",
            data={"mode": "restore", "message_id": message_id, "session_id": session_id},
        )

    @tool(
        name="purge_message_by_id",
        description="PERMANENTLY delete a single message by its message_id — there is no recovery. This is the intentionally-harder path: prefer delete_message_by_id (Trash) unless you must destroy the data for good. Requires confirm=True and Sovereign authorization.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory purge-message"
    )
    async def purge_message_by_id(
        self,
        message_id: int,
        confirm: bool = False,
        session_id: Optional[str] = None,
        reason: str = "agent-initiated",
    ) -> ToolResult:
        """Permanently delete one message by id (no recovery).

        Args:
            message_id: The message to destroy.
            confirm: Must be the literal True to perform the purge.
            session_id: Optional guard — refuse if the message isn't in this
                conversation.
            reason: Audit-trail reason recorded with the purge.
        """
        if not isinstance(confirm, bool):
            return ToolResult.failed(
                "confirm must be a boolean (True/False), "
                f"got {type(confirm).__name__}={confirm!r}"
            )

        storage = self._get_storage()
        if not storage:
            return ToolResult.failed("Storage not available")

        guard = await self._guard_message_session(storage, message_id, session_id)
        if guard is not None:
            return guard

        if not confirm:
            return ToolResult.ok(
                confirmation=(
                    f"Preview only — would PERMANENTLY destroy message {message_id} "
                    f"(call with confirm=True; this cannot be undone). Prefer "
                    f"delete_message_by_id to keep it recoverable."
                ),
                data={"mode": "preview", "message_id": message_id, "session_id": session_id},
            )

        try:
            purged = await storage.purge_conversation_message(
                message_id, self._storage_agent_id(storage), reason
            )
        except Exception as e:
            logger.error(f"purge_message_by_id failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        if not purged:
            return ToolResult.failed(
                f"No message found with id {message_id}"
            )
        return ToolResult.ok(
            confirmation=f"Permanently destroyed message {message_id}",
            data={"mode": "purge", "message_id": message_id, "session_id": session_id},
        )

    @tool(
        name="list_trashed_messages",
        description="List soft-deleted (trashed) individual messages so you can find one to restore_message_by_id or purge_message_by_id. Returns message_id, session_id, role, a short preview, and when it was trashed — most-recently-trashed first. This is the message-level counterpart to list_conversations(include_trashed=True), which lists whole trashed sessions; use this to find messages that were trashed individually (e.g. by delete_messages) inside otherwise-live conversations.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory trash"
    )
    async def list_trashed_messages(self, limit: int = 100) -> ToolResult:
        """List individual soft-deleted messages for navigation (#2025).

        Args:
            limit: Maximum number of trashed messages to return
                (most-recently-trashed first).
        """
        storage = self._get_storage()
        if not storage:
            return ToolResult.failed("Storage not available")

        try:
            limit_val = max(1, min(int(limit), 1000))
        except (TypeError, ValueError):
            limit_val = 100

        try:
            rows = await storage.list_trashed_conversations(limit=limit_val)
        except Exception as e:
            logger.error(f"list_trashed_messages failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        messages = []
        for row in rows:
            meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            content = row.get("content") or ""
            # Unwrap sent-form so the preview is the raw user text, consistent
            # with list_conversations (no-op on assistant / legacy rows).
            preview = extract_raw_user_content(content) if content else ""
            if preview:
                preview = preview[:80] + ("..." if len(preview) > 80 else "")
            messages.append({
                "message_id": row.get("id"),
                "session_id": meta.get("session_id"),
                "role": row.get("role"),
                "preview": preview,
                "deleted_at": row.get("deleted_at"),
            })

        return ToolResult.ok(
            confirmation=f"{len(messages)} trashed message(s)",
            data={"messages": messages, "count": len(messages)},
        )

    @tool(
        name="memory_consolidate",
        description="Consolidate recent messages into narrative episodes, detect temporal patterns, and archive decayed memories. Runs the cognitive memory pipeline that turns raw conversation into structured long-term memory. Safe to schedule periodically (e.g. nightly).",
        category=ToolCategory.MEMORY,
        command_prefix="!memory consolidate"
    )
    async def memory_consolidate(self) -> ToolResult:
        """
        Run the memory consolidation pipeline.

        Invokes MemoryConsolidator.run_consolidation() which:
        - Creates narrative episodes from recent message clusters
        - Detects temporal behavioral patterns
        - Archives memories whose decay strength has fallen below threshold
        """
        memory_system = getattr(self.agent, "memory_system", None)
        if not memory_system:
            return ToolResult.failed("MemorySystem not available on agent")

        from contextlib import AsyncExitStack
        from kestrel_sdk.signals import ResourceLock

        # Serialize against the scheduled cron consolidation, which holds
        # ResourceLock.MEMORY via the dispatcher. Without this, a manual
        # `!memory consolidate` racing the cron tick reads the same empty
        # covered-message-id set and both runs emit duplicate episodes for the
        # same span (round-3 finding). No-op when no dispatcher lock manager is
        # wired (standalone / tests).
        dispatcher = getattr(self.agent, "dispatcher", None)
        lock_manager = (
            getattr(dispatcher, "lock_manager", None)
            if dispatcher is not None
            else None
        )
        agent_name = getattr(self.agent, "agent_name", None)
        if not isinstance(agent_name, str) or not agent_name.strip():
            agent_name = "agent"
        lock_label = f"{agent_name.strip()} MemoryFeature.memory_consolidate"

        try:
            timeout_seconds = _consolidation_timeout_seconds()
            async with AsyncExitStack() as stack:
                owns_memory = getattr(
                    lock_manager, "is_owned_by_current_task", None
                )
                already_owned = (
                    lock_manager is not None
                    and callable(owns_memory)
                    and owns_memory(ResourceLock.MEMORY) is True
                )
                if lock_manager is not None and not already_owned:
                    lock_deadline: asyncio.Timeout | None = None
                    try:
                        # Lock contention is a separate phase from the bounded
                        # consolidation operation. MemorySystem.consolidate()
                        # owns the operation's sole deadline; consuming part of
                        # it here made the outer timer win before the chokepoint
                        # could surface MemoryConsolidationTimeoutError.
                        async with asyncio.timeout(
                            timeout_seconds
                        ) as lock_deadline:
                            await stack.enter_async_context(
                                lock_manager.acquire(
                                    [ResourceLock.MEMORY], label=lock_label
                                )
                            )
                    except TimeoutError:
                        if lock_deadline is None or not lock_deadline.expired():
                            raise
                        logger.error(
                            "memory_consolidate could not acquire the MEMORY "
                            "lock within %gs; consolidation did not start",
                            timeout_seconds,
                        )
                        return ToolResult.failed(
                            "Memory consolidation could not acquire the memory "
                            f"lock within the configured {timeout_seconds:g}-second "
                            "deadline; "
                            "consolidation did not start"
                        )

                # consolidate() is the single bounded chokepoint — it runs
                # consolidation AND the forgetting deletion tier (#1674), so
                # the tool and nightly sleep cycle share identical semantics.
                # A scheduled dispatch already owns MEMORY in this same task;
                # skip only that nested acquisition.
                result = await memory_system.consolidate()
        except MemoryConsolidationTimeoutError as exc:
            if is_execution_control_error(exc):
                raise
            logger.error(
                "memory_consolidate reached its configured deadline: %s", exc
            )
            return ToolResult.failed(
                str(exc),
                data={
                    "abandoned_work": exc.abandoned_work,
                    "drain_record": exc.drain_record,
                },
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"memory_consolidate failed: {e}", exc_info=True)
            return ToolResult.failed(str(e))

        if isinstance(result, dict) and "error" in result:
            return ToolResult.failed(
                str(result["error"]),
                data={k: v for k, v in result.items() if k != "error"},
            )

        result = dict(result or {})

        # Privacy boundary (#2672): a volatile privacy mode gates the entire
        # durable consolidation path, so report "skipped" rather than a false
        # "complete" that would imply episodes/patterns were persisted.
        if result.get("skipped"):
            return ToolResult.ok(
                confirmation=(
                    "Consolidation skipped: the current privacy mode forbids "
                    "durable memory writes, so no episodes, patterns, archival, "
                    "or forgetting were persisted."
                ),
                data=result,
            )

        episodes_deleted = result.get("episodes_deleted", 0)
        episodes_created = result.get("episodes_created", 0)
        patterns_found = result.get("patterns_found", 0)
        messages_archived = result.get("messages_archived", 0)
        forget_clause = (
            f", {episodes_deleted} episode(s) forgotten"
            if episodes_deleted else ""
        )
        return ToolResult.ok(
            confirmation=(
                f"Consolidation complete: {episodes_created} episode(s), "
                f"{patterns_found} pattern(s), "
                f"{messages_archived} message(s) archived{forget_clause}"
            ),
            data=result,
        )


    # ------------------------------------------------------------------
    # Schema-aware recall tools (#628)
    # These read from the typed stores populated by SchemaRouter during
    # message enrichment. Empty results in EPHEMERAL/ISOLATED modes where
    # routing never ran.
    # ------------------------------------------------------------------

    def _alias_read(self) -> Dict[str, Any]:
        """What every fixed alias passes the generic recall read (#4155)."""
        return {
            "storage": getattr(self.agent, "storage", None),
            "registry_db": resolve_feature_database(self.agent),
            "conversation_store": resolve_feature_conversation_store(self.agent),
            "agent_id": self.agent_id,
        }

    async def _alias_page(self, alias, **read: Any):
        """One page of the generic recall read of ``alias``'s node types."""
        return await read_page(**self._alias_read(), node_types=alias.node_types, **read)

    @tool(
        name="recall_action_items",
        description="Deprecated alias of recall(node_type='action_item'), removed in 0.67.0. Retrieve action items the user committed to. Filters: status, creation-date window (days), assignee. Superseded items, and items whose source message is in Trash, are left out; pass include_superseded=True to see superseded ones. Pass the returned next_cursor as cursor for the next page.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory actions",
    )
    async def recall_action_items(
        self,
        status: Optional[str] = None,
        days: Optional[int] = None,
        assignee_concept_id: Optional[str] = None,
        limit: int = 25,
        include_superseded: bool = False,
        cursor: str = "",
    ) -> ToolResult:
        """Action items, newest first: an alias of the generic recall read (#4155).

        The rows are ``recall(node_type='action_item')``'s, narrowed in SQL by
        the filters below, so the limit counts only rows the read returns. An
        item whose source message is in Trash or purged is withheld, and the
        result says how many were (``withheld``).

        Args:
            status: Filter by status ("pending", "done", "cancelled").
                If None, all statuses are returned.
            days: If set, only return items whose `created_at` is within
                the last N days. Note: this is a creation-date window,
                not a due-date window — use update_action_item to set
                a due_date explicitly if you need that.
            assignee_concept_id: Optional person concept id to filter by.
            limit: Max rows returned (1-200, default 25).
            include_superseded: If False (default), excludes items that
                have been superseded by a newer claim.
            cursor: The next_cursor of the previous page, for the same filters.
        """
        if not isinstance(include_superseded, bool):
            return ToolResult.failed(
                "include_superseded must be a boolean, "
                f"got {type(include_superseded).__name__}={include_superseded!r}"
            )

        alias = fixed_recall_alias("recall_action_items")
        try:
            limit_val = alias_limit(limit)
        except RecallRefused as e:
            return alias_refused(alias, e)

        if status is not None:
            status = normalize_choice(status, STATUS_DONE_CANCELLED_ALIASES)
            if status not in ("pending", "done", "cancelled"):
                return ToolResult.failed(
                    f"status must be one of: pending, done, cancelled (got {status!r})"
                )

        since: Optional[str] = None
        if days is not None:
            days_val, err = _coerce_int(days, "days", lo=1, hi=3650)
            if err:
                return ToolResult.failed(err)
            from datetime import datetime, timezone, timedelta
            since = (datetime.now(timezone.utc) - timedelta(days=days_val)).isoformat()

        filters: Dict[str, str] = {}
        if status is not None:
            filters["status"] = status
        if assignee_concept_id is not None:
            filters["assignee_concept_id"] = assignee_concept_id

        try:
            page = await self._alias_page(
                alias,
                limit=limit_val,
                cursor=cursor or None,
                include_retired=include_superseded,
                filters=filters,
                created_since=since,
            )
        except RecallRefused as e:
            return alias_refused(alias, e)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("recall_action_items query failed: %s", e)
            return ToolResult.failed(str(e))

        matching = []
        for row in page.rows:
            n = row.node
            props = n.properties or {}
            matching.append({
                "id": n.node_id,
                "source_message_id": props.get("source_message_id"),
                "text": props.get("text"),
                "status": props.get("status"),
                "assignee_concept_id": props.get("assignee_concept_id"),
                "due_date": props.get("due_date"),
                "confidence": props.get("confidence"),
                "created_at": props.get("created_at"),
                "claim_certainty": props.get("claim_certainty"),
                "claim_source": props.get("claim_source"),
                "temporal_validity": props.get("temporal_validity"),
                "superseded_by": props.get("superseded_by"),
                "home": row.home(),
            })

        filter_clause = ""
        if status:
            filter_clause += f" status={status}"
        if days is not None:
            filter_clause += f" within last {days_val}d"
        if assignee_concept_id:
            filter_clause += f" assignee={assignee_concept_id}"
        return alias_result(
            alias,
            page,
            confirmation=(
                f"Retrieved {len(matching)} action item(s){filter_clause} "
                f"(limit requested: {limit_val})"
            ),
            data={
                "action_items": matching,
                "count": len(matching),
                "limit_requested": limit_val,
                "include_superseded": include_superseded,
            },
        )

    @tool(
        name="update_action_item",
        description="Update an action item's status (pending/done/cancelled), due date, or assignee.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory action update",
    )
    async def update_action_item(
        self,
        item_id: str,
        status: Optional[str] = None,
        due_date: Optional[str] = None,
        assignee_concept_id: Optional[str] = None,
    ) -> ToolResult:
        """Update a single action item graph node. Null fields are preserved."""
        storage = getattr(self.agent, "storage", None)
        if storage is None or not hasattr(storage, "graph"):
            return ToolResult.failed("Graph store not available")

        if status is not None:
            status = normalize_choice(status, STATUS_DONE_CANCELLED_ALIASES)
            if status not in ("pending", "done", "cancelled"):
                return ToolResult.failed(
                    f"status must be one of: pending, done, cancelled (got {status!r})"
                )

        if due_date is not None:
            from datetime import datetime as _dt
            try:
                _dt.fromisoformat(due_date)
            except (TypeError, ValueError):
                return ToolResult.failed(
                    "due_date must be ISO-8601 (YYYY-MM-DD or full datetime), "
                    f"got {due_date!r}"
                )

        if status is None and due_date is None and assignee_concept_id is None:
            return ToolResult.failed("no fields to update")

        try:
            node = await storage.graph.get_node(item_id)
        except Exception as e:
            logger.error("update_action_item lookup failed: %s", e)
            return ToolResult.failed(str(e))
        if node is None or node.node_type != "action_item":
            return ToolResult.failed(f"Action item {item_id} not found")

        props = dict(node.properties or {})
        if props.get("agent_id") != self.agent_id:
            # Don't leak cross-agent mutations.
            return ToolResult.failed(f"Action item {item_id} not found")

        updates: List[str] = []
        if status is not None:
            props["status"] = status
            updates.append(f"status={status}")
        if due_date is not None:
            props["due_date"] = due_date
            updates.append(f"due_date={due_date}")
        if assignee_concept_id is not None:
            props["assignee_concept_id"] = assignee_concept_id
            updates.append(f"assignee={assignee_concept_id}")
        props["updated_at"] = _utc_now_iso()

        from kestrel_sovereign.storage.async_graph_store import GraphNode
        try:
            await storage.graph.add_node(GraphNode(
                node_id=node.node_id,
                node_type=node.node_type,
                label=node.label,
                properties=props,
            ))
        except Exception as e:
            logger.error("update_action_item write failed: %s", e)
            return ToolResult.failed(str(e))

        return ToolResult.ok(
            confirmation=f"Updated action item {item_id}: {', '.join(updates)}",
            data={"item_id": item_id, "updates": updates},
        )

    @tool(
        name="recall_decisions",
        description="Deprecated alias of recall(node_type='decision,strategy_decision'), removed in 0.67.0. Retrieve recorded decisions, newest first: graph nodes of type 'decision' (extracted from conversation) and 'strategy_decision' (from STRATEGY.yaml). Superseded decisions, and decisions whose source message is in Trash, are left out; pass include_superseded=True to see superseded ones. Pass the returned next_cursor as cursor for the next page.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory decisions",
    )
    async def recall_decisions(
        self,
        limit: int = 25,
        include_superseded: bool = False,
        cursor: str = "",
    ) -> ToolResult:
        """Decisions of both types (rv-4244-1): an alias of the generic recall read (#4155).

        One bounded query over both, so the order and the limit are the ones a
        query over the single type gave before ``decision`` was split. A
        decision whose source message is in Trash or purged is withheld, and
        the result says how many were (``withheld``).
        """
        if not isinstance(include_superseded, bool):
            return ToolResult.failed(
                "include_superseded must be a boolean, "
                f"got {type(include_superseded).__name__}={include_superseded!r}"
            )

        alias = fixed_recall_alias("recall_decisions")
        try:
            limit_val = alias_limit(limit)
        except RecallRefused as e:
            return alias_refused(alias, e)

        try:
            page = await self._alias_page(
                alias,
                limit=limit_val,
                cursor=cursor or None,
                include_retired=include_superseded,
            )
        except RecallRefused as e:
            return alias_refused(alias, e)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("recall_decisions failed: %s", e)
            return ToolResult.failed(str(e))

        own = []
        for row in page.rows:
            n = row.node
            props = n.properties or {}
            own.append({
                "id": n.node_id,
                "label": n.label,
                "text": props.get("text"),
                "source_message_id": props.get("source_message_id"),
                "confidence": props.get("confidence"),
                "created_at": props.get("created_at"),
                "claim_certainty": props.get("claim_certainty"),
                "claim_source": props.get("claim_source"),
                "temporal_validity": props.get("temporal_validity"),
                "superseded_by": props.get("superseded_by"),
                "home": row.home(),
            })
        return alias_result(
            alias,
            page,
            confirmation=(
                f"Retrieved {len(own)} decision(s) "
                f"(limit requested: {limit_val})"
            ),
            data={
                "decisions": own,
                "count": len(own),
                "limit_requested": limit_val,
                "include_superseded": include_superseded,
            },
        )

    @tool(
        name="recall_interactions",
        description="Deprecated alias of recall(node_type='message') narrowed to messages that mention a person, removed in 0.67.0. List recent message→person interactions for a given person concept, with sentiment and topics; a message in Trash is left out. Pass the returned next_cursor as cursor for the next page.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory interactions",
    )
    async def recall_interactions(
        self,
        person_concept_id: str,
        limit: int = 25,
        cursor: str = "",
    ) -> ToolResult:
        """Messages that mention a person concept: an alias of the generic recall read (#4155).

        The candidates are the concept's ``mentions`` in-edges, newest
        ``recorded_at`` first, and each message is admitted by the read of
        ``message`` nodes: scoped to this agent and live, not in Trash. The
        limit counts only messages the read returns, so a page whose newest
        messages are in Trash fills from older ones, and the result names what
        it withheld (``withheld``) and where to go on (``next_cursor``).
        """
        alias = fixed_recall_alias("recall_interactions")
        try:
            limit_val = alias_limit(limit)
        except RecallRefused as e:
            return alias_refused(alias, e, person_concept_id=person_concept_id)
        if not isinstance(person_concept_id, str) or not person_concept_id:
            return ToolResult.failed("person_concept_id must be a non-empty string")

        try:
            page = await read_linked_page(
                **self._alias_read(),
                node_type=alias.node_types[0],
                edge_label=MENTIONS_EDGE,
                target_id=person_concept_id,
                limit=limit_val,
                cursor=cursor or None,
            )
        except RecallRefused as e:
            return alias_refused(alias, e, person_concept_id=person_concept_id)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("recall_interactions failed: %s", e)
            return ToolResult.failed(str(e))

        interactions = [
            {
                "message_node_id": row.node.node_id,
                "properties": dict(row.edge.properties or {}),
                "home": row.home(),
            }
            for row in page.rows
        ]
        return alias_result(
            alias,
            page,
            confirmation=(
                f"Retrieved {len(interactions)} interaction(s) for "
                f"{person_concept_id} (limit requested: {limit_val})"
            ),
            data={
                "interactions": interactions,
                "count": len(interactions),
                "person_concept_id": person_concept_id,
                "limit_requested": limit_val,
            },
        )

    @tool(
        name="confirm_person_match",
        description="Resolve an ambiguous person mention by confirming which existing concept it refers to.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory confirm-person",
    )
    async def confirm_person_match(
        self,
        message_id: str,
        mentioned_label: str,
        concept_id: str,
    ) -> ToolResult:
        """Resolve an ambiguous person mention."""
        storage = getattr(self.agent, "storage", None)
        if storage is None or not hasattr(storage, "graph"):
            return ToolResult.failed("Graph store not available")

        target = await storage.graph.get_node(concept_id)
        if target is None:
            return ToolResult.failed(f"Concept {concept_id} not found")

        message_node = f"message:{self.agent_id}:{message_id}"
        # The ambiguous edge was written by SchemaRouter using the same
        # deterministic id shape the linker uses. Normalize the label the
        # same way the linker/router did (lowercased, stripped) so we can
        # find and delete it.
        ambiguous_target = (
            f"concept:{self.agent_id}:{mentioned_label.strip().lower()}"
        )

        try:
            # Write the canonical edge first so we never have a window
            # where neither edge exists.
            await storage.graph.add_edge(
                message_node,
                concept_id,
                "mentions",
                properties={
                    "resolved_from": mentioned_label,
                    "confirmed": True,
                    "confirmed_at": _utc_now_iso(),
                },
            )
        except Exception as e:
            logger.error("confirm_person_match canonical edge write failed: %s", e)
            return ToolResult.failed(str(e))
        # Record the answer where the resolver reads it, so the next mention
        # of this label resolves to the confirmed person instead of asking
        # again (#3259). A single-valued property on the mention's own node:
        # a later confirmation overwrites this one, so a correction takes.
        # Its failure is surfaced like the removal's below: the canonical
        # edge is in place, so the result is partial, not failed.
        resolution_error: Optional[str] = None
        if ambiguous_target != concept_id:
            try:
                mention_node = await storage.graph.get_node(ambiguous_target)
                if mention_node is None:
                    raise LookupError(f"mention node {ambiguous_target} not found")
                properties = dict(mention_node.properties or {})
                properties[RESOLVED_TO_PROPERTY] = concept_id
                properties["resolved_from_message"] = message_id
                properties["resolved_at"] = _utc_now_iso()
                await storage.graph.add_node(GraphNode(
                    node_id=mention_node.node_id,
                    node_type=mention_node.node_type,
                    label=mention_node.label,
                    properties=properties,
                ))
            except Exception as e:
                logger.error("confirm_person_match resolution record failed: %s", e)
                resolution_error = str(e)

        attempted_removal = False
        ambiguous_remove_error: Optional[str] = None
        if ambiguous_target != concept_id:
            try:
                await storage.graph.delete_edge(
                    message_node, ambiguous_target, "mentions"
                )
                attempted_removal = True
            except Exception as e:
                # The canonical edge IS in place; the ambiguous-edge
                # removal failed. Surface as PARTIAL so the LLM cannot
                # claim a clean resolution.
                logger.error(
                    "confirm_person_match: canonical edge written but "
                    "ambiguous edge removal failed: %s", e
                )
                ambiguous_remove_error = str(e)

        if ambiguous_remove_error or resolution_error:
            problems = []
            if ambiguous_remove_error:
                problems.append(
                    f"orphaned ambiguous edge {ambiguous_target} could not "
                    f"be removed: {ambiguous_remove_error}"
                )
            if resolution_error:
                problems.append(
                    "the answer could not be recorded for future mentions, so "
                    f"this label will ask again: {resolution_error}"
                )
            return ToolResult.partial(
                confirmation=(
                    f"Resolved {message_id} → {concept_id}; canonical edge "
                    "written"
                ),
                error="; ".join(problems),
                data={
                    "message_id": message_id,
                    "resolved_to": concept_id,
                    "ambiguous_remove_attempted": attempted_removal,
                    "orphan_edge_target": ambiguous_target if ambiguous_remove_error else None,
                    "future_mentions_recorded": resolution_error is None,
                },
            )

        return ToolResult.ok(
            confirmation=(
                f"Resolved {message_id} → {concept_id}"
                + (
                    f" (delete_edge issued for {ambiguous_target}; "
                    "removal not verified)"
                    if attempted_removal else ""
                )
            ),
            data={
                "message_id": message_id,
                "resolved_to": concept_id,
                "ambiguous_remove_attempted": attempted_removal,
                "ambiguous_target": ambiguous_target if attempted_removal else None,
            },
        )

    @tool(
        name="mark_superseded",
        description="Mark a claim node (decision, strategy_decision or action_item) as superseded by a newer one. Creates a 'supersedes' edge from new to old and sets superseded_by on the old node.",
        category=ToolCategory.MEMORY,
        command_prefix="!memory supersede",
    )
    async def mark_superseded(
        self,
        old_id: str,
        new_id: str,
        reason: Optional[str] = None,
    ) -> ToolResult:
        """Mark old_id as superseded by new_id.

        Only claim-shaped node types (decision, strategy_decision,
        action_item) can be superseded. Both nodes must belong to this agent.
        Routed by the old node's type: a ``strategy_decision`` is a copy of a
        STRATEGY.yaml entry, so the file records its supersession and the node
        is re-projected from it; any other is superseded in place, its graph
        row being the original (rv-4244-1). ``is_strategy_decision`` also
        routes a marked node still typed ``decision`` to the file.

        Args:
            old_id: Node ID of the claim being replaced.
            new_id: Node ID of the replacing claim.
            reason: Optional human-readable reason for the supersession.
        """
        from kestrel_sovereign.storage.schema_router import CLAIM_SHAPED_NODE_TYPES

        storage = getattr(self.agent, "storage", None)
        if storage is None or not hasattr(storage, "graph"):
            return ToolResult.failed("Graph store not available")

        try:
            old_node = await storage.graph.get_node(old_id)
            new_node = await storage.graph.get_node(new_id)
        except Exception as e:
            logger.error("mark_superseded lookup failed: %s", e)
            return ToolResult.failed(str(e))

        if old_node is None:
            return ToolResult.failed(f"Node {old_id} not found")
        old_props = old_node.properties or {}
        if old_props.get("agent_id") != self.agent_id:
            return ToolResult.failed(f"Node {old_id} not found")

        if new_node is None:
            return ToolResult.failed(f"Node {new_id} not found")
        new_props = new_node.properties or {}
        if new_props.get("agent_id") != self.agent_id:
            return ToolResult.failed(f"Node {new_id} not found")

        if old_node.node_type not in CLAIM_SHAPED_NODE_TYPES:
            return ToolResult.failed(
                f"Cannot supersede node of type '{old_node.node_type}'. "
                f"Only {sorted(CLAIM_SHAPED_NODE_TYPES)} nodes can be superseded."
            )
        if new_node.node_type not in CLAIM_SHAPED_NODE_TYPES:
            return ToolResult.failed(
                f"Replacement node must be a claim type "
                f"({sorted(CLAIM_SHAPED_NODE_TYPES)}), "
                f"got '{new_node.node_type}'."
            )

        from kestrel_sovereign.features.strategic_memory.decision_index import (
            is_strategy_decision,
        )

        if is_strategy_decision(old_node):
            return await self._supersede_strategy_decision(
                storage.graph, old_id, new_id, reason, seen=old_props
            )

        edge_props = {"reason": reason, "superseded_at": _utc_now_iso()}
        try:
            await storage.graph.add_edge(
                new_id, old_id, "supersedes", properties=edge_props
            )
        except Exception as e:
            logger.error("mark_superseded edge write failed: %s", e)
            return ToolResult.failed(str(e))

        old_props["superseded_by"] = new_id
        old_props["superseded_at"] = edge_props["superseded_at"]
        if reason:
            old_props["superseded_reason"] = reason

        from kestrel_sovereign.storage.async_graph_store import GraphNode
        try:
            await storage.graph.add_node(GraphNode(
                node_id=old_node.node_id,
                node_type=old_node.node_type,
                label=old_node.label,
                properties=old_props,
            ))
        except Exception as e:
            # The 'supersedes' edge has been written; the old node's
            # superseded_by property is stale. Surface as PARTIAL so the
            # LLM cannot claim a clean supersession.
            logger.error("mark_superseded property update failed: %s", e)
            return ToolResult.partial(
                confirmation=(
                    f"supersedes edge written: {new_id} -> {old_id}"
                ),
                error=(
                    f"superseded_by property could not be set on {old_id}: "
                    f"{e}; recall_action_items / recall_decisions will not "
                    "filter the old claim out until this is repaired"
                ),
                data={
                    "old_id": old_id,
                    "new_id": new_id,
                    "reason": reason,
                    "edge_written": True,
                    "property_updated": False,
                },
            )

        return ToolResult.ok(
            confirmation=(
                f"Marked {old_id} as superseded by {new_id}"
                + (f" ({reason})" if reason else "")
            ),
            data={
                "old_id": old_id,
                "new_id": new_id,
                "reason": reason,
                "edge_written": True,
                "property_updated": True,
            },
        )

    async def _supersede_strategy_decision(
        self,
        graph: Any,
        old_id: str,
        new_id: str,
        reason: Optional[str],
        *,
        seen: Dict[str, Any],
    ) -> ToolResult:
        """Supersede a decision whose canonical home is STRATEGY.yaml (#4154).

        The node is a projection of a STRATEGY.yaml entry, and the next
        reindex projects the file over it. So the supersession is written to
        the file first, by strategic memory, which then re-projects the node;
        only after that is the ``supersedes`` edge added. When the file cannot
        take it, nothing of this supersession is written to either store.
        ``seen`` is the old node's properties as read for this call: the file
        is written only if it still gives the decision the supersession they
        show.

        ``get_feature`` returns a disabled feature too. Strategic memory
        refuses the write when disabled, under the lock it writes under, so a
        disable landing after this lookup is refused as well.
        """
        from kestrel_sovereign.features.strategic_memory.feature import (
            StrategicMemoryFeature,
        )

        base = {"old_id": old_id, "new_id": new_id, "reason": reason}
        get_feature = getattr(self.agent, "get_feature", None)
        strategic = get_feature("StrategicMemoryFeature") if callable(get_feature) else None
        if not isinstance(strategic, StrategicMemoryFeature):
            return ToolResult.failed(
                f"{old_id} is a decision recorded in STRATEGY.yaml, and strategic "
                "memory is not loaded to record its supersession there. Nothing "
                "was written: a supersession only the graph held would be undone "
                "the next time the file is indexed.",
                data={**base, "yaml_written": False, "edge_written": False,
                      "property_updated": False},
            )

        superseded_at = _utc_now_iso()
        outcome = await strategic.supersede_decision(
            old_id, new_id, superseded_at=superseded_at, seen=seen, reason=reason
        )
        if not outcome.recorded:
            return ToolResult.failed(
                f"Could not record in STRATEGY.yaml that {old_id} was superseded: "
                f"{outcome.error} Nothing was written.",
                data={**base, "yaml_written": False, "conflict": outcome.conflict,
                      "reread_from_disk": outcome.reread,
                      "edge_written": False, "property_updated": False},
            )

        problems: List[str] = []
        if not outcome.projected:
            problems.append(
                f"the node {old_id} was not re-projected from STRATEGY.yaml, so "
                "recall_decisions will not filter it out until the next reindex"
            )
        edge_written = True
        try:
            await graph.add_edge(
                new_id,
                old_id,
                "supersedes",
                properties={"reason": reason, "superseded_at": superseded_at},
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("mark_superseded edge write failed: %s", e)
            edge_written = False
            problems.append(
                f"the supersedes edge {new_id} -> {old_id} could not be written: {e}"
            )
        data = {**base, "yaml_written": True, "edge_written": edge_written,
                "property_updated": outcome.projected}
        if problems:
            return ToolResult.partial(
                confirmation=(
                    f"STRATEGY.yaml records {old_id} as superseded by {new_id}"
                ),
                error="; ".join(problems),
                data=data,
            )
        return ToolResult.ok(
            confirmation=(
                f"Marked {old_id} as superseded by {new_id} in STRATEGY.yaml"
                + (f" ({reason})" if reason else "")
            ),
            data=data,
        )


def _utc_now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()
