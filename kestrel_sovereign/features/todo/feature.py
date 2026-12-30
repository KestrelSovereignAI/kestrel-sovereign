"""Durable active todo queue for operational work tracking.

Todos are intentionally separate from memory ``action_item`` nodes:
action items are passive extracted memories, while ``todo_item`` nodes
are an agent-operated queue for active loops across turns and wakes.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.paged_text import page_read_result
from kestrel_sovereign.features.enum_coerce import normalize_choice as _normalize_choice
from kestrel_sovereign.storage.async_graph_store import GraphNode

logger = logging.getLogger(__name__)


TODO_NODE_TYPE = "todo_item"

OPEN_STATUSES = {"open", "in_progress", "waiting", "blocked"}
TERMINAL_STATUSES = {"done", "cancelled"}
TODO_STATUSES = OPEN_STATUSES | TERMINAL_STATUSES
TODO_SCOPES = {"session", "global", "repo", "issue", "agent"}
TODO_PRIORITIES = {"low", "normal", "high", "urgent"}

# Synonyms LLMs reliably reach for that map cleanly onto the canonical sets.
# The middle priority is ``normal`` here, but every model defaults to
# ``medium`` (the universal low/medium/high taxonomy), so accept it rather than
# hard-failing the call. Likewise for hyphen/space variants of ``in_progress``
# and common status synonyms. Normalization is case-insensitive.
_PRIORITY_ALIASES = {
    "medium": "normal", "med": "normal", "moderate": "normal",
    "critical": "urgent", "p0": "urgent", "p1": "high", "p2": "normal", "p3": "low",
}
_STATUS_ALIASES = {
    "in-progress": "in_progress", "in progress": "in_progress",
    "inprogress": "in_progress", "wip": "in_progress",
    "todo": "open", "pending": "open", "active": "open",
    "complete": "done", "completed": "done", "finished": "done",
    "canceled": "cancelled", "cancel": "cancelled", "abandoned": "cancelled",
}
_SCOPE_ALIASES: dict = {}
# ``todo_complete`` outcomes are done|cancelled|superseded. Models reach for
# American spelling (``canceled``), bare verbs (``cancel``/``supersede``), and
# completion synonyms; map them onto the canonical values instead of failing.
_OUTCOME_ALIASES = {
    "complete": "done", "completed": "done", "finished": "done", "resolved": "done",
    "canceled": "cancelled", "cancel": "cancelled", "abandoned": "cancelled",
    "dropped": "cancelled", "wontfix": "cancelled", "won't do": "cancelled",
    "supersede": "superseded", "replaced": "superseded", "obsolete": "superseded",
    "obsoleted": "superseded", "duplicate": "superseded",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _shape_todo_part(props: Dict[str, Any]) -> Dict[str, Any]:
    """Project a stored todo's props onto the compact delta the console's
    ``todo`` part renderer consumes (#1894).

    Only the fields the card paints travel to the client — id/title/status/
    scope/priority/terminal_condition/updated_at plus a trimmed ``links`` list
    (type/target/title/status/url). The rich internal props (source_turn,
    completion_evidence, next_check_at, …) are deliberately withheld so the
    part payload stays small and carries no more than the card needs. Free-form
    string fields (title/terminal_condition/link titles) are passed through
    verbatim; the renderer owns their sanitization per the part-registry
    contract.
    """
    links: List[Dict[str, Any]] = []
    for link in props.get("links") or []:
        if not isinstance(link, dict):
            continue
        links.append(
            {
                "type": link.get("type"),
                "target": link.get("target"),
                "title": link.get("title"),
                "status": link.get("status"),
                "url": link.get("url"),
            }
        )
    return {
        "id": props.get("id"),
        "title": props.get("title"),
        "status": props.get("status"),
        "scope": props.get("scope"),
        "priority": props.get("priority"),
        "terminal_condition": props.get("terminal_condition"),
        "links": links,
        "updated_at": props.get("updated_at"),
    }


def _as_list(
    value: Optional[Any], *, field: str
) -> tuple[Optional[List[Any]], Optional[str]]:
    if value is None:
        return None, None
    if not isinstance(value, list):
        return None, f"{field} must be a list"
    return list(value), None


def _as_dict(
    value: Optional[Any], *, field: str
) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    if value is None:
        return None, None
    if not isinstance(value, dict):
        return None, f"{field} must be an object"
    return dict(value), None


def _ok_with_warnings(
    confirmation: str, data: Dict[str, Any], warnings: List[str]
) -> ToolResult:
    """An OK result for a committed write, carrying any projection warnings."""
    if warnings:
        confirmation = f"{confirmation} (warning: {'; '.join(warnings)})"
    return ToolResult.ok(
        confirmation=confirmation, data={**data, "warnings": warnings}
    )


def _coerce_limit(
    value: Any, *, default: int = 50, maximum: int = 500
) -> tuple[Optional[int], Optional[str]]:
    if value is None:
        return default, None
    try:
        limit = int(value)
    except (TypeError, ValueError):
        return None, f"limit must be an integer, got {value!r}"
    if limit < 1 or limit > maximum:
        return None, f"limit must be in [1, {maximum}], got {limit}"
    return limit, None


class TodoFeature(Feature):
    """Active operational todo queue exposed as agent tools."""

    @property
    def tool_description(self) -> str:
        return (
            "Manage durable active todos across sessions, external jobs, "
            "evidence gates, and restart/workflow loops"
        )

    @property
    def promote_tools_on_startup(self) -> bool:
        return True

    async def initialize(self):
        self.agent_id = (
            getattr(self.agent, "did", None)
            or getattr(self.agent, "agent_id", None)
            or "default"
        )
        self.enabled = True

    def _graph(self):
        storage = getattr(self.agent, "storage", None)
        return getattr(storage, "graph", None)

    def _current_turn_id(self) -> Optional[str]:
        getter = getattr(self.agent, "_get_current_turn_id", None)
        if callable(getter):
            try:
                return getter()
            except Exception:
                return None
        return None

    def _current_session_id(self) -> Optional[str]:
        return getattr(self.agent, "_active_session_id", None) or getattr(
            self.agent, "session_id", None
        )

    def _shape(self, node: GraphNode) -> Dict[str, Any]:
        props = dict(node.properties or {})
        props.setdefault("id", node.node_id)
        props.setdefault("title", node.label)
        return props

    def _validate_status(self, status: Optional[str]) -> Optional[str]:
        if status is not None and status not in TODO_STATUSES:
            return f"status must be one of {', '.join(sorted(TODO_STATUSES))}, got {status!r}"
        return None

    def _validate_scope(self, scope: Optional[str]) -> Optional[str]:
        if scope is not None and scope not in TODO_SCOPES:
            return f"scope must be one of {', '.join(sorted(TODO_SCOPES))}, got {scope!r}"
        return None

    def _validate_priority(self, priority: Optional[str]) -> Optional[str]:
        if priority is not None and priority not in TODO_PRIORITIES:
            return f"priority must be one of {', '.join(sorted(TODO_PRIORITIES))}, got {priority!r}"
        return None

    async def _get_owned_node(self, todo_id: str) -> tuple[Optional[GraphNode], Optional[str]]:
        graph = self._graph()
        if graph is None:
            return None, "Graph store not available"
        try:
            node = await graph.get_node(todo_id)
        except Exception as e:
            logger.error("todo lookup failed: %s", e, exc_info=True)
            return None, str(e)
        if node is None or node.node_type != TODO_NODE_TYPE:
            return None, f"Todo {todo_id} not found"
        if (node.properties or {}).get("agent_id") != self.agent_id:
            return None, f"Todo {todo_id} not found"
        return node, None

    def _emit_todo_part(self, props: Dict[str, Any]) -> None:
        """Emit a typed ``todo`` part (delta) for the mutated item (#1894).

        Rides the in-band part collector so the console renders the changed
        todo as its own component bubble, in stream order, and persists it for
        replay. ``emit_part`` is a no-op off a streaming turn, so this is safe
        on every call path (background loops, wakes, direct CLI). Best-effort:
        a part-emission failure must never fail the underlying mutation.
        """
        try:
            from kestrel_sovereign.agent.parts import emit_part

            part = _shape_todo_part(props)
            emit_part("todo", part, part_id=part.get("id"))
        except Exception as exc:  # noqa: BLE001
            logger.debug("todo emit_part failed: %s", exc)

    async def _persist(self, props: Dict[str, Any]) -> None:
        await self._graph().add_node(
            GraphNode(
                node_id=props["id"],
                node_type=TODO_NODE_TYPE,
                label=props["title"][:120],
                properties=props,
            )
        )

    async def _project_edge(
        self,
        source_id: str,
        target_id: str,
        label: str,
        properties: Dict[str, Any],
        *,
        external_reference: bool = False,
    ) -> List[str]:
        """Write a graph edge that projects a todo change already persisted.

        The todo node is the record and the edge only mirrors it into the
        graph. By the time this runs the todo is durable, so a failed edge is
        returned as a warning for the caller's successful result, never as
        its error: reporting a committed write as failed invites a retry that
        repeats it (#3091).
        """
        try:
            graph = self._graph()
            write = (
                graph.add_external_reference_edge
                if external_reference
                else graph.add_edge
            )
            await write(source_id, target_id, label, properties)
        except Exception as e:  # noqa: BLE001 - reported to the caller
            logger.warning(
                "todo %s graph edge %s -> %s was not written: %s",
                label,
                source_id,
                target_id,
                e,
                exc_info=True,
            )
            return [f"The todo is saved, but its {label} graph edge was not: {e}"]
        return []

    async def active_preturn_items(
        self, limit: int = 200,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Active todos for pre-turn context injection (#1907 — the deferred
        #1832 follow-up).

        Returns ``{"session": [...], "global_active": [...]}``:
        - ``session``: every active (non-terminal, non-superseded) todo whose
          ``source_turn.session_id`` matches the current session — so the agent
          sees what THIS conversation still owes.
        - ``global_active``: active ``in_progress``/``waiting`` todos from OTHER
          sessions — the cross-session loops that must survive wakes/restarts.

        Non-tool (plain dicts, not a ``ToolResult``) so the always-on
        operational pre-turn block can render it. Best-effort: empty lists on
        any failure — must never break a turn.

        Queries each ACTIVE status directly (the status column is indexed) and
        merges, rather than fetching an unfiltered page and filtering in
        memory: otherwise a backlog of newer terminal/superseded rows could
        fill ``limit`` and bury the very active loops this path exists to
        surface (codex review). ``limit`` is per-status.
        """
        empty: Dict[str, List[Dict[str, Any]]] = {"session": [], "global_active": []}
        graph = self._graph()
        if graph is None:
            return empty
        session_id = self._current_session_id()

        async def _by_status(status: str) -> List[GraphNode]:
            try:
                return await graph.query_nodes_by_type_and_property(
                    TODO_NODE_TYPE,
                    filters={"agent_id": self.agent_id, "status": status},
                    order_by_created=True,
                    limit=limit,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug("active_preturn_items[%s] query failed: %s", status, e)
                return []

        # OPEN_STATUSES are the only non-terminal statuses; querying just these
        # means terminal rows can never crowd out active ones.
        results = await asyncio.gather(
            *[_by_status(s) for s in sorted(OPEN_STATUSES)]
        )

        session_items: List[Dict[str, Any]] = []
        global_active: List[Dict[str, Any]] = []
        seen: set = set()
        for batch in results:
            for node in batch:
                item = self._shape(node)
                tid = item.get("id")
                if tid in seen:
                    continue
                seen.add(tid)
                if item.get("superseded_by"):
                    continue
                status = item.get("status", "open")
                # Defense-in-depth: we queried active statuses, but don't trust
                # a backend that ignores the filter to never return terminal rows.
                if status in TERMINAL_STATUSES or status not in OPEN_STATUSES:
                    continue
                item_session = (item.get("source_turn") or {}).get("session_id")
                if session_id is not None and item_session == session_id:
                    session_items.append(item)
                elif status in {"in_progress", "waiting"} and item.get("scope") != "session":
                    # Cross-session rollup is for non-session-scoped loops only.
                    # A scope='session' todo belongs to ITS conversation —
                    # surfacing it elsewhere breaks scoping (codex review r3).
                    global_active.append(item)

        # The per-status gather concatenates results status-by-status, so the
        # merged lists are status-grouped, not globally newest-first. Re-sort by
        # recency so the downstream display cap surfaces the MOST RECENT active
        # loops rather than whichever status sorted first (codex review r4).
        def _recency(it: Dict[str, Any]) -> str:
            return str(it.get("updated_at") or it.get("created_at") or "")

        session_items.sort(key=_recency, reverse=True)
        global_active.sort(key=_recency, reverse=True)
        return {"session": session_items, "global_active": global_active}

    @tool(
        name="todo_add",
        description=(
            "Create a durable active todo with terminal criteria and optional "
            "external links."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!todo add",
    )
    async def todo_add(
        self,
        title: str,
        description: str = "",
        scope: str = "session",
        status: str = "open",
        priority: str = "normal",
        owner: Optional[str] = None,
        links: Optional[List[Dict[str, Any]]] = None,
        terminal_condition: Optional[str] = None,
        next_check_at: Optional[str] = None,
        source_metadata: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        """Create a todo item.

        scope: one of session, global, repo, issue, agent (default session).
        status: one of open, in_progress, waiting, blocked (default open).
        priority: one of low, normal, high, urgent (default normal). Common
        synonyms like "medium" → normal and "critical" → urgent are accepted.
        """
        if self._graph() is None:
            return ToolResult.failed("Graph store not available")
        if not title or not str(title).strip():
            return ToolResult.failed("title is required")
        # Accept the synonyms LLMs reach for (e.g. priority="medium") instead of
        # hard-failing; normalized to the canonical enum before validate/store.
        scope = _normalize_choice(scope, _SCOPE_ALIASES)
        status = _normalize_choice(status, _STATUS_ALIASES)
        priority = _normalize_choice(priority, _PRIORITY_ALIASES)
        for validator, value in (
            (self._validate_scope, scope),
            (self._validate_status, status),
            (self._validate_priority, priority),
        ):
            err = validator(value)
            if err:
                return ToolResult.failed(err)
        link_list, err = _as_list(links, field="links")
        if err:
            return ToolResult.failed(err)
        metadata, err = _as_dict(source_metadata, field="source_metadata")
        if err:
            return ToolResult.failed(err)

        now = _utc_now_iso()
        if status == "done":
            return ToolResult.failed(
                "todo_add cannot create a todo already marked done; create it "
                "active, then use todo_complete with evidence when the "
                "terminal condition is satisfied"
            )
        todo_id = f"todo:{uuid4().hex}"
        metadata = metadata or {}
        metadata.setdefault("turn_id", self._current_turn_id())
        metadata.setdefault("session_id", self._current_session_id())
        props = {
            "id": todo_id,
            "agent_id": self.agent_id,
            "title": str(title).strip(),
            "description": description or "",
            "scope": scope,
            "status": status,
            "priority": priority,
            "owner": owner or self.agent_id,
            "links": link_list or [],
            "terminal_condition": terminal_condition,
            "next_check_at": next_check_at,
            "source_turn": metadata,
            "superseded_by": None,
            "created_at": now,
            "updated_at": now,
            "completed_at": now if status in TERMINAL_STATUSES else None,
        }
        try:
            await self._persist(props)
        except Exception as e:
            logger.error("todo_add write failed: %s", e, exc_info=True)
            return ToolResult.failed(str(e))

        self._emit_todo_part(props)
        return ToolResult.ok(
            confirmation=f"Created todo {todo_id}: {props['title']}",
            data={"todo": props},
        )

    @tool(
        name="todo_update",
        description=(
            "Update an active todo without marking it complete unless status "
            "is explicitly terminal."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!todo update",
    )
    async def todo_update(
        self,
        todo_id: str,
        title: Optional[str] = None,
        description: Optional[str] = None,
        scope: Optional[str] = None,
        status: Optional[str] = None,
        priority: Optional[str] = None,
        owner: Optional[str] = None,
        links: Optional[List[Dict[str, Any]]] = None,
        terminal_condition: Optional[str] = None,
        next_check_at: Optional[str] = None,
        superseded_by: Optional[str] = None,
        source_metadata: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        """Update a todo. Null fields are preserved.

        scope/status/priority accept the same canonical values and synonyms as
        todo_add (e.g. priority="medium" → normal).
        """
        node, err = await self._get_owned_node(todo_id)
        if err:
            return ToolResult.failed(err)
        # Normalize the same synonyms as todo_add (only non-None fields change).
        scope = _normalize_choice(scope, _SCOPE_ALIASES)
        status = _normalize_choice(status, _STATUS_ALIASES)
        priority = _normalize_choice(priority, _PRIORITY_ALIASES)
        for validator, value in (
            (self._validate_scope, scope),
            (self._validate_status, status),
            (self._validate_priority, priority),
        ):
            err = validator(value)
            if err:
                return ToolResult.failed(err)
        link_list, err = _as_list(links, field="links")
        if err:
            return ToolResult.failed(err)
        metadata, err = _as_dict(source_metadata, field="source_metadata")
        if err:
            return ToolResult.failed(err)

        props = dict(node.properties or {})
        updates: List[str] = []
        for key, value in (
            ("title", title),
            ("description", description),
            ("scope", scope),
            ("status", status),
            ("priority", priority),
            ("owner", owner),
            ("terminal_condition", terminal_condition),
            ("next_check_at", next_check_at),
            ("superseded_by", superseded_by),
        ):
            if value is not None:
                props[key] = value
                updates.append(key)
        if link_list is not None:
            props["links"] = link_list
            updates.append("links")
        if metadata is not None:
            props.setdefault("source_turn", {})
            props["source_turn"].update(metadata)
            updates.append("source_metadata")
        if not updates:
            return ToolResult.failed("no fields to update")

        if status == "done":
            return ToolResult.failed(
                "use todo_complete with terminal_condition_satisfied=True "
                "and evidence to mark this todo done"
            )
        if status in TERMINAL_STATUSES:
            props["completed_at"] = props.get("completed_at") or _utc_now_iso()
        elif status is not None:
            props["completed_at"] = None
        props["updated_at"] = _utc_now_iso()

        try:
            await self._persist(props)
        except Exception as e:
            logger.error("todo_update write failed: %s", e, exc_info=True)
            return ToolResult.failed(str(e))
        warnings: List[str] = []
        if superseded_by:
            warnings = await self._project_edge(
                superseded_by,
                todo_id,
                "supersedes",
                {"created_at": props["updated_at"], "agent_id": self.agent_id},
            )

        self._emit_todo_part(props)
        return _ok_with_warnings(
            f"Updated todo {todo_id}: {', '.join(updates)}",
            {"todo": props, "updates": updates},
            warnings,
        )

    @tool(
        name="todo_link_task",
        description=(
            "Attach an external reference to a todo, such as a GitHub issue, "
            "coding workflow run, A2A task, scheduled job, restart request, "
            "action item, or evidence URL."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!todo link",
    )
    async def todo_link_task(
        self,
        todo_id: str,
        link_type: str,
        target: str,
        title: Optional[str] = None,
        status: Optional[str] = None,
        url: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        """Append one external link to a todo.

        Idempotent on ``(todo_id, link_type, target)``: repeating a call
        returns the existing link unchanged instead of adding a second one.
        """
        node, err = await self._get_owned_node(todo_id)
        if err:
            return ToolResult.failed(err)
        meta, err = _as_dict(metadata, field="metadata")
        if err:
            return ToolResult.failed(err)
        if not link_type or not target:
            return ToolResult.failed("link_type and target are required")

        props = dict(node.properties or {})
        links = list(props.get("links") or [])
        existing = next(
            (
                link
                for link in links
                if isinstance(link, dict)
                and link.get("type") == link_type
                and link.get("target") == target
            ),
            None,
        )
        if existing is not None:
            # The earlier call may have stored the link but not its edge
            # (#3091), so the projection is retried; it is an idempotent upsert.
            warnings = await self._project_link_edge(todo_id, existing)
            return _ok_with_warnings(
                f"Todo {todo_id} already links {link_type}:{target}; "
                "returned the existing link unchanged",
                {"todo": props, "link": existing, "already_linked": True},
                warnings,
            )

        now = _utc_now_iso()
        link = {
            "type": link_type,
            "target": target,
            "title": title,
            "status": status,
            "url": url,
            "metadata": meta or {},
            "created_at": now,
        }
        links.append(link)
        props["links"] = links
        props["updated_at"] = now

        try:
            await self._persist(props)
        except Exception as e:
            logger.error("todo_link_task write failed: %s", e, exc_info=True)
            return ToolResult.failed(str(e))

        warnings = await self._project_link_edge(todo_id, link)
        return _ok_with_warnings(
            f"Linked {link_type}:{target} to todo {todo_id}",
            {"todo": props, "link": link, "already_linked": False},
            warnings,
        )

    async def _project_link_edge(
        self, todo_id: str, link: Dict[str, Any]
    ) -> List[str]:
        """Write the ``linked_to`` edge for a link stored on the todo.

        The target names something outside the graph (a GitHub issue, a
        URL), so the edge is an external reference: only the todo's
        ownership is checked.
        """
        return await self._project_edge(
            todo_id,
            f"{link['type']}:{link['target']}",
            "linked_to",
            {"link": link, "agent_id": self.agent_id},
            external_reference=True,
        )

    @tool(
        name="todo_list",
        description=(
            "List durable todos by scope/status/owner, excluding superseded "
            "items by default."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!todo list",
    )
    async def todo_list(
        self,
        scope: Optional[str] = None,
        status: Optional[str] = None,
        owner: Optional[str] = None,
        include_done: bool = False,
        include_superseded: bool = False,
        limit: int = 50,
        offset: int = 0,
        content_sha256: str = "",
    ) -> ToolResult:
        """List todo items with optional filters.

        Args:
            offset: Use next_offset from the previous page with the same query.
            content_sha256: Copy content_sha256 from the first page to continue.
        """
        graph = self._graph()
        if graph is None:
            return ToolResult.failed("Graph store not available")
        for validator, value in (
            (self._validate_scope, scope),
            (self._validate_status, status),
        ):
            err = validator(value)
            if err:
                return ToolResult.failed(err)
        limit_val, err = _coerce_limit(limit)
        if err:
            return ToolResult.failed(err)

        filters: Dict[str, Any] = {"agent_id": self.agent_id}
        if scope:
            filters["scope"] = scope
        if status:
            filters["status"] = status
        if owner:
            filters["owner"] = owner
        try:
            nodes = await graph.query_nodes_by_type_and_property(
                TODO_NODE_TYPE,
                filters=filters,
                order_by_created=True,
                keyset=True,
                limit=limit_val,
            )
        except Exception as e:
            logger.error("todo_list query failed: %s", e, exc_info=True)
            return ToolResult.failed(str(e))

        todos = []
        for node in nodes:
            item = self._shape(node)
            if not include_done and item.get("status") in TERMINAL_STATUSES:
                continue
            if not include_superseded and item.get("superseded_by"):
                continue
            todos.append(item)

        result = ToolResult.ok(
            confirmation=f"Retrieved {len(todos)} todo(s)",
            data={"todos": todos, "count": len(todos), "limit_requested": limit_val},
        )
        return page_read_result(
            result, tool_name="todo_list", offset=offset, content_sha256=content_sha256,
        )

    @tool(
        name="todo_complete",
        description=(
            "Mark a todo done only when its terminal condition is explicitly "
            "satisfied, or cancel/supersede it with a reason."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!todo complete",
    )
    async def todo_complete(
        self,
        todo_id: str,
        outcome: str = "done",
        evidence: Optional[str] = None,
        terminal_condition_satisfied: bool = False,
        superseded_by: Optional[str] = None,
    ) -> ToolResult:
        """Complete, cancel, or supersede a todo.

        outcome: one of done, cancelled, superseded (default done). Common
        synonyms are accepted and normalized (e.g. completed→done,
        canceled/cancel→cancelled, supersede/duplicate→superseded). ``done``
        requires terminal_condition_satisfied=True; cancelled/superseded do not.
        """
        outcome = _normalize_choice(outcome, _OUTCOME_ALIASES)
        if outcome not in {"done", "cancelled", "superseded"}:
            return ToolResult.failed(
                f"outcome must be one of cancelled, done, superseded, got {outcome!r}"
            )
        node, err = await self._get_owned_node(todo_id)
        if err:
            return ToolResult.failed(err)

        props = dict(node.properties or {})
        terminal_condition = props.get("terminal_condition")
        if outcome == "done" and not terminal_condition_satisfied:
            return ToolResult.failed(
                "terminal_condition is not satisfied; leave the todo active until "
                "the condition is met or cancel/supersede it",
                data={"terminal_condition": terminal_condition, "todo": props},
            )

        now = _utc_now_iso()
        props["status"] = "cancelled" if outcome in {"cancelled", "superseded"} else "done"
        props["completion_evidence"] = evidence
        props["terminal_condition_satisfied"] = bool(terminal_condition_satisfied)
        props["updated_at"] = now
        props["completed_at"] = now
        if superseded_by:
            props["superseded_by"] = superseded_by

        try:
            await self._persist(props)
        except Exception as e:
            logger.error("todo_complete write failed: %s", e, exc_info=True)
            return ToolResult.failed(str(e))
        warnings: List[str] = []
        if superseded_by:
            warnings = await self._project_edge(
                superseded_by,
                todo_id,
                "supersedes",
                {"created_at": now, "agent_id": self.agent_id},
            )

        self._emit_todo_part(props)
        return _ok_with_warnings(
            f"Completed todo {todo_id} as {props['status']}",
            {"todo": props},
            warnings,
        )

    @tool(
        name="todo_rollup",
        description=(
            "Summarize pending/waiting/in-progress todos across sessions "
            "and linked systems."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!todo rollup",
    )
    async def todo_rollup(
        self,
        include_done: bool = False,
        limit: int = 100,
    ) -> ToolResult:
        """Return global rollup grouped by status, scope, and link type."""
        graph = self._graph()
        if graph is None:
            return ToolResult.failed("Graph store not available")
        limit_val, err = _coerce_limit(limit, maximum=1000)
        if err:
            return ToolResult.failed(err)

        try:
            nodes = await graph.query_nodes_by_type_and_property(
                TODO_NODE_TYPE,
                filters={"agent_id": self.agent_id},
                order_by_created=True,
                limit=limit_val,
            )
        except Exception as e:
            logger.error("todo_rollup query failed: %s", e, exc_info=True)
            return ToolResult.failed(str(e))

        by_status: Dict[str, int] = {}
        by_scope: Dict[str, int] = {}
        linked_systems: Dict[str, int] = {}
        active: List[Dict[str, Any]] = []
        waiting_or_in_progress: List[Dict[str, Any]] = []

        for node in nodes:
            item = self._shape(node)
            if item.get("superseded_by"):
                continue
            status = item.get("status", "open")
            if not include_done and status in TERMINAL_STATUSES:
                continue
            scope = item.get("scope", "global")
            by_status[status] = by_status.get(status, 0) + 1
            by_scope[scope] = by_scope.get(scope, 0) + 1
            for link in item.get("links") or []:
                if isinstance(link, dict):
                    link_type = str(link.get("type") or "unknown")
                    linked_systems[link_type] = linked_systems.get(link_type, 0) + 1
            if status in OPEN_STATUSES:
                active.append(item)
            if status in {"in_progress", "waiting"}:
                waiting_or_in_progress.append(item)

        return ToolResult.ok(
            confirmation=(
                f"Todo rollup: {len(active)} active item(s), "
                f"{len(waiting_or_in_progress)} in_progress/waiting"
            ),
            data={
                "active": active,
                "waiting_or_in_progress": waiting_or_in_progress,
                "counts": {
                    "by_status": by_status,
                    "by_scope": by_scope,
                    "linked_systems": linked_systems,
                },
                "limit_requested": limit_val,
            },
        )
