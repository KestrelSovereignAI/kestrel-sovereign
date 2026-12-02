"""
Save Feature for Kestrel Agent.

Provides persistent storage for content with embeddings for semantic search.
Supports saving:
- Stashes (persisted context)
- Files (documents)
- Conversation excerpts
- Structured items (recipes, stories, etc.)

All saved items get embeddings for semantic retrieval via !recall.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult
from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.enum_coerce import normalize_choice as _normalize_choice
from kestrel_sovereign.features.registered_recall import (
    MAX_PAGE_SIZE,
    WITHHELD_REASONS,
    RecallRefused,
    list_recall_types,
    parse_node_types,
    read_node,
    read_page,
)
from kestrel_sovereign.features.storage_access import (
    hides_persisted_user_content,
    resolve_feature_conversation_store,
    resolve_feature_database,
)
from kestrel_sovereign.storage.saved_items_store import (
    SavedItemsStore, SavedItemType, SourceType
)

logger = logging.getLogger(__name__)


class SaveFeature(Feature):
    """
    Persistent storage with semantic search.

    Provides tools for:
    - Saving stashes to long-term storage
    - Saving files and documents
    - Saving conversation excerpts
    - Recalling saved items via semantic search
    """

    @property
    def tool_description(self) -> str:
        return "Save content for later retrieval - stashes, files, excerpts, structured items"

    @property
    def promote_tools_on_startup(self) -> bool:
        # #1578 (B): SaveFeature owns durable operator-critical tools
        # (save_item, save_stash, save_file, etc.) that the agent
        # needs available from turn 1. Forcing a subagent-dispatch
        # hop first creates a UX cliff where an LLM trying to use
        # save_item fluently hits "not advertised". Pinned by
        # _promote_startup_feature_tools so LRU eviction can't
        # silently drop these in a long session (#1580 / D).
        return True

    async def initialize(self):
        """Initialize the save feature with required references."""
        self.storage = getattr(self.agent, 'storage', None)
        persisted_content_hidden = self._persistent_content_hidden()
        self._db = (
            None
            if persisted_content_hidden
            else resolve_feature_database(self.agent)
        )
        self.context_manager = getattr(self.agent, 'context_manager', None)
        self.agent_id = self.agent.did
        self._saved_items_store = None

        if not self.storage:
            logger.warning("SaveFeature initialized without storage - tools may not work")
        if persisted_content_hidden:
            logger.info(
                "SaveFeature persistent tools disabled by current privacy mode"
            )

        logger.info("SaveFeature initialized")

    def _persistent_content_hidden(self) -> bool:
        return hides_persisted_user_content(self.agent)

    def _get_store(self) -> Optional[SavedItemsStore]:
        """Get or create the saved items store."""
        if self._persistent_content_hidden():
            return None
        if self._db is None:
            self._db = resolve_feature_database(self.agent)
        if self._saved_items_store is None and self._db:
            self._saved_items_store = SavedItemsStore(
                self._db,
                self.agent_id,
                llm_service=getattr(self.agent, "llm_service", None),
            )
        return self._saved_items_store

    def _privacy_unavailable_result(self) -> ToolResult:
        return ToolResult.failed(
            "Saved items are unavailable in the current privacy mode"
        )

    # Valid item_type values, derived from the SavedItemType enum so the
    # set never drifts from the storage layer (#1946). Free-form item_type
    # was silently persisted and then unfindable via recall/recall_list,
    # which only ever query these known types.
    _VALID_ITEM_TYPES = tuple(t.value for t in SavedItemType)

    # Synonyms/plurals LLMs reach for that map onto the canonical item types
    # (stash, file, excerpt, structured). Normalized before validation so a
    # natural phrasing succeeds instead of being mis-filed under a custom type.
    _ITEM_TYPE_ALIASES = {
        "stashes": "stash",
        "files": "file", "document": "file", "documents": "file", "doc": "file",
        "excerpts": "excerpt", "snippet": "excerpt", "snippets": "excerpt",
        "quote": "excerpt",
        "structures": "structured", "record": "structured", "records": "structured",
        "data": "structured", "json": "structured", "object": "structured",
    }

    @classmethod
    def _normalize_item_type(cls, raw: str) -> str:
        """Normalize an item_type string for comparison: strip + lowercase, then
        map a known synonym/plural onto its canonical type. Unknown values pass
        through (lower-cased) so genuine typos still hit the validator."""
        return _normalize_choice(raw or "", cls._ITEM_TYPE_ALIASES)

    @classmethod
    def _item_type_error(cls, normalized: str, *, context: str = "save") -> ToolResult:
        valid = ", ".join(cls._VALID_ITEM_TYPES)
        if context == "filter":
            guidance = (
                "Drop the item_type filter to search across all types (legacy "
                "items mis-filed under a custom type still surface in an "
                "unfiltered recall, with their real type shown in results)."
            )
        else:
            guidance = (
                "Use schema_id (e.g. 'recipe', 'user_story') for finer typing "
                "of a 'structured' item — item_type itself must be one of the "
                "values above or the saved item becomes unfindable via recall."
            )
        return ToolResult.failed(
            f"Unknown item_type {normalized!r}. Valid types are: {valid}. "
            + guidance,
            data={
                "item_type": normalized,
                "valid_item_types": list(cls._VALID_ITEM_TYPES),
            },
        )

    @staticmethod
    def _parse_tags(raw: str) -> List[str]:
        return [t.strip() for t in raw.split(",") if t.strip()] if raw else []

    @staticmethod
    def _saved_item_partial_or_ok(
        *,
        item: Any,
        confirmation: str,
        data: Dict[str, Any],
    ) -> ToolResult:
        """Surface no-embedding saves as PARTIAL.

        Saving succeeded, but if the item has no embedding the user
        will never find it via semantic !recall — only via exact-name
        list/get. The agent must speak that limitation rather than
        narrate an unconditional "saved" success.
        """
        if not getattr(item, "embedding", None):
            return ToolResult.partial(
                confirmation=confirmation,
                error=(
                    "saved without an embedding — semantic recall will not "
                    "find this item; only !recall list / !recall get by id "
                    "can retrieve it. Re-save once embeddings are available "
                    "if semantic search is needed."
                ),
                data=data,
            )
        return ToolResult.ok(confirmation=confirmation, data=data)

    @tool(
        name="save_stash",
        description="Save a stash to long-term storage for later retrieval. The stash content gets an embedding so you can find it later with semantic search.",
        category=ToolCategory.MEMORY,
        command_prefix="!save stash"
    )
    async def save_stash(
        self,
        stash_id: str = "",
        name: str = "",
        summary: str = "",
        tags: str = ""
    ) -> ToolResult:
        """
        Persist a stash to long-term storage.

        Args:
            stash_id: Specific stash to save (default: most recent)
            name: Name for the saved item (default: stash name)
            summary: Optional summary for search
            tags: Comma-separated tags for filtering
        """
        store = self._get_store()
        if not store:
            if self._persistent_content_hidden():
                return self._privacy_unavailable_result()
            return ToolResult.failed("Storage not available")

        if not self.context_manager:
            return ToolResult.failed("Context manager not available")

        try:
            conv_store = self.context_manager._get_conversation_store()
            if not conv_store:
                return ToolResult.failed("Conversation store not available")

            if stash_id:
                stashed = await conv_store.get_stashed_messages(stash_id=stash_id)
                stash_name = stash_id
            else:
                stashes = await conv_store.list_stashes()
                if not stashes:
                    return ToolResult.failed("No stashes found")
                stash_id = stashes[0]["stash_id"]
                stash_name = stashes[0].get("name", stash_id)
                stashed = await conv_store.get_stashed_messages(stash_id=stash_id)

            if not stashed:
                return ToolResult.failed(
                    f"Stash {stash_id} is empty or not found",
                    data={"stash_id": stash_id},
                )

            messages_content = []
            for msg in stashed:
                role = msg.get("role", "unknown")
                content = msg.get("content", "")
                messages_content.append(f"{role}: {content}")

            content_json = json.dumps({
                "stash_id": stash_id,
                "stash_name": stash_name,
                "message_count": len(stashed),
                "messages": stashed
            })

            source_ref = json.dumps({
                "stash_id": stash_id,
                "message_ids": [m.get("id") for m in stashed]
            })

            tag_list = self._parse_tags(tags)

            if not summary:
                preview = "\n".join(messages_content)[:500]
                summary = f"Stash '{stash_name}' with {len(stashed)} messages: {preview}..."

            item = await store.save_item(
                item_type=SavedItemType.STASH.value,
                name=name or stash_name,
                content=content_json,
                summary=summary,
                source_type=SourceType.CONVERSATION.value,
                source_ref=source_ref,
                tags=tag_list,
                metadata={"original_stash_id": stash_id}
            )

        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"save_stash failed: {e}")
            return ToolResult.failed(str(e))

        data = {
            "success": True,
            "saved_item_id": item.id,
            "name": item.name,
            "message_count": len(stashed),
            "has_embedding": item.embedding is not None,
        }
        return self._saved_item_partial_or_ok(
            item=item,
            confirmation=f"Saved stash '{item.name}' as item {item.id} ({len(stashed)} messages)",
            data=data,
        )

    @tool(
        name="save_excerpt",
        description=(
            "Save conversation messages for later retrieval. Use this to "
            "preserve important discussions, decisions, or information. The "
            "target selects which messages: 'last_N' (e.g. last_10) for the "
            "most recent N messages, or 'ids:1,2,3' for specific message ids."
        ),
        category=ToolCategory.MEMORY,
        command_prefix="!save excerpt"
    )
    async def save_excerpt(
        self,
        target: str,
        name: str,
        summary: str = "",
        tags: str = ""
    ) -> ToolResult:
        """
        Save conversation excerpt to long-term storage.

        Args:
            target: Messages to save - "last_N" or "ids:1,2,3"
            name: Name for the saved excerpt
            summary: Optional summary for search
            tags: Comma-separated tags
        """
        store = self._get_store()
        if not store:
            if self._persistent_content_hidden():
                return self._privacy_unavailable_result()
            return ToolResult.failed("Storage not available")

        if not self.context_manager:
            return ToolResult.failed("Context manager not available")

        requested_n: Optional[int] = None

        try:
            conv_store = self.context_manager._get_conversation_store()
            if not conv_store:
                return ToolResult.failed("Conversation store not available")

            if target.startswith("last_"):
                try:
                    requested_n = int(target.split("_")[1])
                    all_messages = await conv_store.get_full_history_with_ids()
                    messages = (
                        all_messages[-requested_n:]
                        if len(all_messages) >= requested_n
                        else all_messages
                    )
                except ValueError:
                    return ToolResult.failed(
                        f"Invalid last_N format: {target}",
                        data={"target": target},
                    )
            elif target.startswith("ids:"):
                try:
                    ids_str = target[4:]
                    message_ids = [int(x.strip()) for x in ids_str.split(",")]
                    messages = await conv_store.get_messages_by_ids(message_ids)
                except ValueError:
                    return ToolResult.failed(
                        f"Invalid message IDs: {target}",
                        data={"target": target},
                    )
            else:
                return ToolResult.failed(
                    f"Invalid target: {target}. Use 'last_N' or 'ids:1,2,3'",
                    data={"target": target},
                )

            if not messages:
                return ToolResult.failed("No messages found", data={"target": target})

            content_json = json.dumps({
                "message_count": len(messages),
                "messages": messages
            })

            source_ref = json.dumps({
                "message_ids": [m.get("id") for m in messages]
            })

            tag_list = self._parse_tags(tags)

            if not summary:
                messages_text = []
                for msg in messages[:3]:
                    role = msg.get("role", "")
                    content = msg.get("content", "")[:200]
                    messages_text.append(f"{role}: {content}")
                summary = f"{len(messages)} messages: " + " | ".join(messages_text)

            item = await store.save_item(
                item_type=SavedItemType.EXCERPT.value,
                name=name,
                content=content_json,
                summary=summary,
                source_type=SourceType.CONVERSATION.value,
                source_ref=source_ref,
                tags=tag_list
            )

        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"save_excerpt failed: {e}")
            return ToolResult.failed(str(e))

        data: Dict[str, Any] = {
            "success": True,
            "saved_item_id": item.id,
            "name": item.name,
            "message_count": len(messages),
            "has_embedding": item.embedding is not None,
        }

        # Composite PARTIAL: shortfall on last_N AND/OR no embedding.
        partial_errs: List[str] = []
        if requested_n is not None and len(messages) < requested_n:
            data["requested_count"] = requested_n
            data["shortfall"] = requested_n - len(messages)
            partial_errs.append(
                f"requested last_{requested_n} but only {len(messages)} "
                "messages were available; the saved excerpt is shorter "
                "than requested"
            )
        if not item.embedding:
            partial_errs.append(
                "saved without an embedding — semantic recall will not "
                "find this excerpt; only !recall list / !recall get by id "
                "can retrieve it"
            )

        confirmation = f"Saved excerpt '{item.name}' as item {item.id} ({len(messages)} messages)"
        if partial_errs:
            return ToolResult.partial(
                confirmation=confirmation,
                error=" | ".join(partial_errs),
                data=data,
            )
        return ToolResult.ok(confirmation=confirmation, data=data)

    @tool(
        name="save_item",
        description=(
            "Save arbitrary content (text, JSON) for later retrieval. Good for "
            "recipes, notes, decisions, and other content you want to recall. "
            "item_type must be one of: stash, file, excerpt, structured "
            "(default: structured) — do NOT invent your own type or the item "
            "becomes unfindable via recall. To finely type a 'structured' item "
            "(recipe, user_story, etc.) pass schema_id, not a custom item_type."
        ),
        category=ToolCategory.MEMORY,
        command_prefix="!save item"
    )
    async def save_item(
        self,
        name: str,
        content: str,
        item_type: str = "structured",
        summary: str = "",
        tags: str = "",
        schema_id: str = ""
    ) -> ToolResult:
        """
        Save arbitrary content to long-term storage.

        Args:
            name: Name for the item
            content: The content to save (text or JSON)
            item_type: One of stash | file | excerpt | structured
                (default: structured). Must match a SavedItemType value or the
                item is unrecoverable via recall. Use schema_id for finer typing.
            summary: Optional summary for search
            tags: Comma-separated tags
            schema_id: Optional schema identifier (e.g., "recipe", "user_story")
        """
        store = self._get_store()
        if not store:
            if self._persistent_content_hidden():
                return self._privacy_unavailable_result()
            return ToolResult.failed("Storage not available")

        normalized_type = self._normalize_item_type(item_type)
        if normalized_type not in self._VALID_ITEM_TYPES:
            return self._item_type_error(normalized_type)

        try:
            tag_list = self._parse_tags(tags)

            item = await store.save_item(
                item_type=normalized_type,
                name=name,
                content=content,
                summary=summary or content[:500],
                source_type=SourceType.MANUAL.value,
                schema_id=schema_id if schema_id else None,
                tags=tag_list
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"save_item failed: {e}")
            return ToolResult.failed(str(e))

        data = {
            "success": True,
            "saved_item_id": item.id,
            "name": item.name,
            "item_type": item.item_type,
            "has_embedding": item.embedding is not None,
        }
        return self._saved_item_partial_or_ok(
            item=item,
            confirmation=f"Saved item '{item.name}' (id={item.id}, type={item.item_type})",
            data=data,
        )

    @tool(
        name="recall",
        description=(
            "Search saved items, or list remembered records of a registered "
            "node type. With query: find previously saved stashes, excerpts, "
            "files, and items by meaning; legacy learned-fact graph rows may "
            "also appear by keyword during the compatibility window. Optional "
            "item_type filter must be one of: stash, file, excerpt, structured; "
            "passing one scopes the search to saved items only. With node_type "
            "(see recall_types; several may be joined by commas) and no query: "
            "list that type's records newest first, a page at a time (limit up "
            "to 200; pass the returned next_cursor as cursor for the next "
            "page). Retired records are left out unless include_retired=True."
        ),
        category=ToolCategory.MEMORY,
        command_prefix="!recall"
    )
    async def recall(
        self,
        query: Optional[str] = None,
        item_type: str = "",
        limit: int = 5,
        node_type: str = "",
        cursor: str = "",
        include_retired: bool = False,
    ) -> ToolResult:
        """
        Semantic search across saved items, or a paged read of a node type.

        Args:
            query: Search query (searches by meaning, not just keywords)
            item_type: Filter by type — one of stash | file | excerpt | structured
            limit: Maximum results to return
            node_type: A registered node type to list instead of searching
            cursor: The next_cursor of the previous page of a node_type read
            include_retired: Include superseded or resolved records in a node_type read
        """
        if node_type:
            if query or item_type:
                return ToolResult.failed(
                    "recall with node_type lists that type's records; it takes "
                    "no query or item_type. Drop node_type to search saved items.",
                    data={"node_type": node_type, "query": query, "item_type": item_type},
                )
            return await self._recall_node_type(
                node_type, limit=limit, cursor=cursor, include_retired=include_retired
            )
        if cursor or include_retired is not False:
            return ToolResult.failed(
                "cursor and include_retired apply to a node_type read",
                data={"cursor": cursor, "include_retired": include_retired},
            )
        if query is None:
            return ToolResult.failed(
                "recall needs a query to search saved items, or a node_type to "
                "list (recall_types lists them)",
                data={"query": query},
            )
        store = self._get_store()
        if not store:
            if self._persistent_content_hidden():
                return self._privacy_unavailable_result()
            return ToolResult.failed("Storage not available")

        filter_type: Optional[str] = None
        if item_type:
            filter_type = self._normalize_item_type(item_type)
            if filter_type not in self._VALID_ITEM_TYPES:
                return self._item_type_error(filter_type, context="filter")

        # #2020: when no embedding provider is configured, semantic
        # search silently degrades to a keyword (text-LIKE) scan. Detect
        # that up front so an empty result reads as "semantic search
        # unavailable" rather than a false "no matching memory".
        semantic_available = store.has_embedding_service()

        try:
            results = await store.search(
                query=query,
                item_type=filter_type,
                limit=limit
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"recall failed: {e}")
            return ToolResult.failed(str(e))

        formatted = []
        for r in results:
            item = r["item"]
            formatted.append({
                "id": item["id"],
                "name": item["name"],
                "type": item["item_type"],
                "summary": item.get("summary", "")[:200],
                "score": round(r["score"], 3),
                "tags": item.get("tags", []),
                "created_at": item.get("created_at")
            })

        # #2020 compatibility: historical ``learned_fact`` graph nodes live
        # outside saved items, so retain this read-only fallback until their
        # migration is complete. New ``save_fact`` writes are canonical
        # assertions, not graph rows; canonical recall is owned by the later
        # semantic read cutover rather than this legacy compatibility path.
        fact_matches: List[Dict[str, Any]] = []
        if not filter_type:
            fact_matches = await self._recall_learned_facts(query, limit)
            formatted.extend(fact_matches)

        data = {
            "success": True,
            "query": query,
            "result_count": len(formatted),
            "results": formatted,
            "semantic_search_available": semantic_available,
            "fact_match_count": len(fact_matches),
        }

        # Honesty signal: an empty semantic result with no embedding
        # provider is "search couldn't run", not "nothing matched".
        unavailable_note = (
            " (semantic search unavailable — no embedding provider configured;"
            " keyword fallback only)"
            if not semantic_available
            else ""
        )

        if not formatted:
            return ToolResult.ok(
                confirmation=f"No matches for query: {query!r}{unavailable_note}",
                data=data,
            )
        return ToolResult.ok(
            confirmation=(
                f"Found {len(formatted)} match(es) for {query!r}{unavailable_note}"
            ),
            data=data,
        )

    async def _recall_learned_facts(
        self, query: str, limit: int
    ) -> List[Dict[str, Any]]:
        """Keyword search over ``learned_fact`` Knowledge Graph nodes.

        This reads only historical ``learned_fact`` graph rows.  New explicit
        facts are canonical assertions and deliberately do not write this
        compatibility projection.
        """
        # Production wraps storage in ``PrivacyEnforcingStorage``, whose
        # canonical surface is the facade method ``get_nodes_by_type``
        # (mirrored on ``AsyncStorage``). Prefer that; only fall back to a
        # raw ``.graph`` attribute for bare/legacy storage objects.
        getter = getattr(self.storage, "get_nodes_by_type", None)
        if getter is None:
            graph = getattr(self.storage, "graph", None)
            getter = getattr(graph, "get_nodes_by_type", None)
        if getter is None:
            return []

        terms = [t for t in query.lower().split() if t]
        if not terms:
            return []

        try:
            nodes = await getter("learned_fact")
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"recall learned_fact lookup failed: {e}")
            return []

        prefix = f"fact:{self.agent_id}:"
        scored: List[Dict[str, Any]] = []
        for node in nodes:
            node_id = getattr(node, "node_id", "")
            # DB is per-agent, but fact ids are agent-namespaced; keep the
            # guard so a shared/migrated DB can't leak another agent's facts.
            if node_id and not node_id.startswith(prefix):
                continue
            props = getattr(node, "properties", None) or {}
            subject = str(props.get("subject", ""))
            predicate = str(props.get("predicate", ""))
            value = str(props.get("value", ""))
            haystack = " ".join(
                [subject, predicate, value, str(getattr(node, "label", ""))]
            ).lower()
            hits = sum(1 for t in terms if t in haystack)
            if hits == 0:
                continue
            scored.append(
                {
                    "node": node,
                    "hits": hits,
                    "summary": f"{subject}.{predicate} = {value}",
                    "value": value,
                    "subject": subject,
                    "predicate": predicate,
                    "node_id": node_id,
                    "confidence": props.get("confidence"),
                    "saved_at": props.get("saved_at"),
                }
            )

        scored.sort(key=lambda m: m["hits"], reverse=True)
        formatted: List[Dict[str, Any]] = []
        for m in scored[: max(0, limit)]:
            formatted.append(
                {
                    "id": m["node_id"],
                    "name": m["summary"],
                    "type": "learned_fact",
                    "summary": m["summary"][:200],
                    "score": round(m["hits"] / len(terms), 3),
                    "tags": [],
                    "created_at": m["saved_at"],
                    "subject": m["subject"],
                    "predicate": m["predicate"],
                    "value": m["value"],
                    "confidence": m["confidence"],
                }
            )
        return formatted

    def _recall_refused(self, error: RecallRefused, data: Dict[str, Any]) -> ToolResult:
        return ToolResult.failed(str(error), data={**data, "refused": error.reason})

    async def _recall_node_type(
        self, node_type: str, *, limit: Any, cursor: str, include_retired: Any
    ) -> ToolResult:
        """``recall(node_type=...)``: one page of the generic read (#4155)."""
        request = {"node_type": node_type, "cursor": cursor or None}
        try:
            page = await read_page(
                storage=self.storage,
                registry_db=resolve_feature_database(self.agent),
                conversation_store=resolve_feature_conversation_store(self.agent),
                agent_id=self.agent_id,
                node_types=parse_node_types(node_type),
                limit=limit,
                cursor=cursor or None,
                include_retired=include_retired,
            )
        except RecallRefused as error:
            return self._recall_refused(error, request)
        except Exception as error:
            if is_execution_control_error(error):
                raise
            logger.error(f"recall(node_type={node_type!r}) failed: {error}")
            return ToolResult.failed(str(error), data=request)
        data = {"success": True, **page.to_dict()}
        notes = []
        if page.limit_clamped:
            notes.append(f"limit clamped to {page.limit} (max {MAX_PAGE_SIZE})")
        if page.withheld:
            notes.append(
                "withheld "
                + ", ".join(f"{count} {reason}" for reason, count in sorted(page.withheld.items()))
            )
        if page.next_cursor:
            notes.append("more may remain: pass next_cursor as cursor")
        suffix = f" ({'; '.join(notes)})" if notes else ""
        confirmation = (
            f"Recalled {len(page.rows)} {', '.join(page.node_types)} "
            f"record(s){suffix}"
        )
        short = page.stopped_short_note()
        if short is not None:
            return ToolResult.partial(confirmation=confirmation, error=short, data=data)
        return ToolResult.ok(confirmation=confirmation, data=data)

    async def _recall_get_node(
        self, node_type: str, node_id: str, *, include_retired: Any
    ) -> ToolResult:
        """``recall_get(node_type=...)``: one node through the generic read (#4155)."""
        request = {"node_type": node_type, "item_id": node_id}
        try:
            lookup = await read_node(
                storage=self.storage,
                registry_db=resolve_feature_database(self.agent),
                conversation_store=resolve_feature_conversation_store(self.agent),
                agent_id=self.agent_id,
                node_type=node_type,
                node_id=node_id,
                include_retired=include_retired,
            )
        except RecallRefused as error:
            return self._recall_refused(error, request)
        except Exception as error:
            if is_execution_control_error(error):
                raise
            logger.error(f"recall_get(node_type={node_type!r}) failed: {error}")
            return ToolResult.failed(str(error), data=request)
        if lookup.row is None:
            # Another agent's row reads as absent, not as withheld.
            if lookup.missing in ("not_found", "foreign"):
                message = f"{node_type} {node_id} is not found"
            else:
                message = (
                    f"{node_type} {node_id} is withheld: "
                    f"{WITHHELD_REASONS[lookup.missing]}"
                )
            return ToolResult.failed(message, data={**request, "missing": lookup.missing})
        return ToolResult.ok(
            confirmation=f"Retrieved {node_type} {node_id}",
            data={"success": True, "result": lookup.row.to_dict()},
        )

    @tool(
        name="recall_types",
        description=(
            "List the registered node types recall(node_type=...) and "
            "recall_get(node_type=...) can read: each type's owning feature, "
            "canonical home, whether its graph record is the original or a "
            "projection, whether it is governed, and, for a type the generic "
            "read does not serve, why."
        ),
        category=ToolCategory.MEMORY,
        # One word, so the command-policy token names this command. Routing
        # follows the longest registered prefix (#4253), but the policy gates
        # still key on a command's first word (#4306): they would judge
        # "!recall types" as "!recall" while routing sent it here.
        command_prefix="!recall-types"
    )
    async def recall_types(self) -> ToolResult:
        """List the node type registry as the generic recall read sees it."""
        registry_db = resolve_feature_database(self.agent)
        if registry_db is None:
            return ToolResult.failed("The node type registry is not available")
        try:
            types = await list_recall_types(registry_db)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"recall_types failed: {e}")
            return ToolResult.failed(str(e))
        served = [t.entry.node_type for t in types if t.served]
        return ToolResult.ok(
            confirmation=(
                f"{len(types)} registered node type(s); the generic read serves "
                f"{len(served)}: {', '.join(served)}"
            ),
            data={
                "success": True,
                "count": len(types),
                "types": [t.to_dict() for t in types],
                "served": served,
            },
        )

    @tool(
        name="recall_list",
        description=(
            "List all saved items, optionally filtered by type. Optional "
            "item_type filter must be one of: stash, file, excerpt, structured."
        ),
        category=ToolCategory.MEMORY,
        command_prefix="!recall list"
    )
    async def recall_list(
        self,
        item_type: str = "",
        limit: int = 20
    ) -> ToolResult:
        """
        List saved items.

        Args:
            item_type: Filter by type — one of stash | file | excerpt | structured
            limit: Maximum items to return
        """
        store = self._get_store()
        if not store:
            if self._persistent_content_hidden():
                return self._privacy_unavailable_result()
            return ToolResult.failed("Storage not available")

        filter_type: Optional[str] = None
        if item_type:
            filter_type = self._normalize_item_type(item_type)
            if filter_type not in self._VALID_ITEM_TYPES:
                return self._item_type_error(filter_type, context="filter")

        try:
            items = await store.list_items(
                item_type=filter_type,
                limit=limit
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"recall_list failed: {e}")
            return ToolResult.failed(str(e))

        formatted = []
        for item in items:
            formatted.append({
                "id": item.id,
                "name": item.name,
                "type": item.item_type,
                "summary": item.summary[:100] if item.summary else "",
                "tags": item.tags,
                "created_at": item.created_at.isoformat() if item.created_at else None
            })

        data = {
            "success": True,
            "count": len(formatted),
            "items": formatted,
        }
        return ToolResult.ok(
            confirmation=f"Listed {len(formatted)} saved item(s)"
            + (f" (type={filter_type})" if filter_type else ""),
            data=data,
        )

    @tool(
        name="recall_get",
        description=(
            "Get the full content of a saved item by ID, or, with node_type, "
            "one record of that registered node type by its node id."
        ),
        category=ToolCategory.MEMORY,
        command_prefix="!recall get"
    )
    async def recall_get(
        self, item_id: str, node_type: str = "", include_retired: bool = False
    ) -> ToolResult:
        """
        Get full content of a saved item, or one registered node.

        Args:
            item_id: The ID of the item to retrieve (a node id with node_type)
            node_type: The registered node type the record has (see recall_types)
            include_retired: Return the record even if it is superseded or resolved
        """
        if node_type:
            return await self._recall_get_node(
                node_type, item_id, include_retired=include_retired
            )
        if include_retired is not False:
            return ToolResult.failed(
                "include_retired applies to a node_type read",
                data={"include_retired": include_retired},
            )
        store = self._get_store()
        if not store:
            if self._persistent_content_hidden():
                return self._privacy_unavailable_result()
            return ToolResult.failed("Storage not available")

        try:
            item = await store.get_by_id(item_id)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"recall_get failed: {e}")
            return ToolResult.failed(str(e))

        if not item:
            return ToolResult.failed(
                f"Item not found: {item_id}",
                data={"item_id": item_id},
            )

        return ToolResult.ok(
            confirmation=f"Retrieved item {item_id}",
            data={"success": True, "item": item.to_dict()},
        )

    @tool(
        name="recall_delete",
        description="Delete a saved item by ID.",
        category=ToolCategory.MEMORY,
        command_prefix="!recall delete"
    )
    async def recall_delete(self, item_id: str) -> ToolResult:
        """
        Delete a saved item.

        Args:
            item_id: The ID of the item to delete
        """
        store = self._get_store()
        if not store:
            if self._persistent_content_hidden():
                return self._privacy_unavailable_result()
            return ToolResult.failed("Storage not available")

        try:
            item = await store.get_by_id(item_id)
            if not item:
                return ToolResult.failed(
                    f"Item not found: {item_id}",
                    data={"item_id": item_id},
                )
            await store.delete_item(item_id)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"recall_delete failed: {e}")
            return ToolResult.failed(str(e))

        return ToolResult.ok(
            confirmation=f"Deleted item {item_id} ({item.name!r})",
            data={"success": True, "deleted_id": item_id, "deleted_name": item.name},
        )
