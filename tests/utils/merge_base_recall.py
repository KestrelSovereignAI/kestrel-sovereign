"""The five fixed recall tools' reads as they were at the merge base, for parity tests.

rv-4155-1 measures ``test_alias_parity`` against each fixed tool AT THE MERGE
BASE, not against the aliases that replaced them. These are frozen copies of
the row-producing part of each tool at 032ca1ba7 (identical to 2c76eed2):
``MemoryFeature.recall_action_items``, ``recall_decisions`` and
``recall_interactions``, and ``ledger_index.recall_nodes``, which
``StrategicMemoryFeature.recall_patterns`` / ``recall_blockers`` returned.
Do not "fix" them: a difference between an alias and these is either a
deliberate, named withholding or a regression.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from kestrel_sovereign.features.strategic_memory.ledger_index import _label

DECISION_NODE_TYPES = ("decision", "strategy_decision")
_LEDGER_PROJECTION_SOURCE = "strategic_memory"


async def recall_action_items(
    graph: Any,
    agent_id: str,
    *,
    status: Optional[str] = None,
    days: Optional[int] = None,
    assignee_concept_id: Optional[str] = None,
    limit: int = 25,
    include_superseded: bool = False,
) -> List[Dict[str, Any]]:
    since = None
    if days is not None:
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    filters: dict = {"agent_id": agent_id}
    if status is not None:
        filters["status"] = status
    if assignee_concept_id is not None:
        filters["assignee_concept_id"] = assignee_concept_id
    nodes = await graph.query_nodes_by_type_and_property(
        "action_item",
        filters=filters,
        created_since=since,
        order_by_created=True,
        limit=limit,
    )
    matching = []
    for n in nodes:
        props = n.properties or {}
        if not include_superseded and props.get("superseded_by"):
            continue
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
        })
    return matching


async def recall_decisions(
    graph: Any, agent_id: str, *, limit: int = 25, include_superseded: bool = False
) -> List[Dict[str, Any]]:
    nodes = await graph.query_nodes_by_type_and_property(
        DECISION_NODE_TYPES,
        filters={"agent_id": agent_id},
        order_by_created=True,
        limit=limit,
    )
    own = []
    for n in nodes:
        props = n.properties or {}
        if not include_superseded and props.get("superseded_by"):
            continue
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
        })
    return own


async def recall_interactions(
    graph: Any, agent_id: str, *, person_concept_id: str, limit: int = 25
) -> List[Dict[str, Any]]:
    edges = await graph.get_edges(person_concept_id, direction="in")
    agent_prefix = f"message:{agent_id}:"
    interactions = [
        {
            "message_node_id": e.source_id,
            "properties": e.properties or {},
        }
        for e in edges
        if e.label == "mentions" and e.source_id.startswith(agent_prefix)
    ]
    interactions.sort(
        key=lambda i: (i.get("properties") or {}).get("recorded_at") or "",
        reverse=True,
    )
    return interactions[:limit]


async def recall_ledger_rows(
    graph: Any,
    agent_id: str,
    node_type: str,
    *,
    include_retired: bool = False,
    limit: int = 25,
) -> List[Dict[str, Any]]:
    """``ledger_index.recall_nodes``: the rows recall_patterns / recall_blockers returned."""
    filters: Dict[str, Any] = {"agent_id": agent_id, "source": _LEDGER_PROJECTION_SOURCE}
    if not include_retired:
        filters["status"] = "active"
    nodes = await graph.query_nodes_by_type_and_property(
        node_type,
        filters=filters,
        order_by_created=True,
        limit=max(1, int(limit)),
    )
    return [
        {
            "node_id": node.node_id,
            **(node.properties or {}),
            "label": _label((node.properties or {}).get("text")),
        }
        for node in (nodes or [])
    ]
