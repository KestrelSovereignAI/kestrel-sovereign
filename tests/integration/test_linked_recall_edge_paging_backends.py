"""A linked recall reads a concept's in-edges a bounded page at a time (#4260).

``read_linked_page``, behind ``recall_interactions``, loaded every
``mentions`` in-edge of a concept on every page, and the store would bind any
number of node ids in one ``IN`` list. It now pages the edges by keyset
(:meth:`AsyncGraphStore.query_in_edges`) and fetches their nodes in chunks of
:data:`MAX_NODE_IDS_PER_QUERY`. Both are SQL whose order and bind limits
differ by backend, so every case runs on SQLite and on PostgreSQL. The
PostgreSQL case is in the native-PostgreSQL lane, where a skip is a failure.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from kestrel_sovereign.features import registered_recall
from kestrel_sovereign.features.registered_recall import (
    LINK_ORDER_PROPERTY,
    MAX_PAGE_SIZE,
    MAX_SCAN_QUERIES,
    MENTIONS_EDGE,
    read_linked_page,
)
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.async_graph_store import (
    MAX_NODE_IDS_PER_QUERY,
    AsyncGraphStore,
    EdgePagePosition,
    GraphNode,
)
from kestrel_sovereign.storage.db.postgres import PostgresBackend
from tests.utils.postgres_schema import (
    disposable_postgres_schema,
    pgvector_schema,
    postgres_test_url,
    with_search_path,
)
from tests.utils.recall_storage import governed_storage

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

AGENT = "did:test:linked-recall"
OTHER = "did:test:linked-recall-other"
CONCEPT = f"concept:{AGENT}:alice"

#: More in-edges than either backend binds parameters in one statement:
#: SQLite 32,766 by default, asyncpg 32,767.
PARAMETER_LIMIT_EDGES = 33_000

_EPOCH = datetime(2026, 7, 1, tzinfo=timezone.utc)


async def _no_schema(database):
    pass


@pytest.fixture(
    params=["sqlite", pytest.param("postgres", marks=pytest.mark.native_postgres)]
)
async def stores(request, tmp_path):
    """``(wrapper, raw)``: a governed store for ``AGENT`` on each backend."""
    if request.param == "sqlite":
        async with governed_storage(str(tmp_path / "kestrel.db"), AGENT) as pair:
            yield pair
        return
    dsn = postgres_test_url()
    if not dsn:
        pytest.skip("TEST_POSTGRES_URL is required for the PostgreSQL case")
    admin = await AsyncDatabase.postgres(
        dsn, min_pool_size=1, max_pool_size=1, schema_initializer=_no_schema
    )
    try:
        # Installed first, outside the test's schema, so the storage boot's
        # CREATE EXTENSION cannot put pgvector inside a schema dropped below.
        # Its schema stays off the path: it may hold Kestrel tables, and
        # nothing here needs a vector.
        await pgvector_schema(admin)
        async with disposable_postgres_schema(admin, "linked_recall") as schema:
            backend = PostgresBackend(
                with_search_path(dsn, schema), min_pool_size=1, max_pool_size=4
            )
            async with governed_storage(None, AGENT, backend=backend) as pair:
                yield pair
    finally:
        await admin.close()


def _stamp(minute):
    return (_EPOCH + timedelta(minutes=minute)).isoformat()


async def _concept(raw):
    await raw.graph.add_node(GraphNode(
        node_id=CONCEPT, node_type="concept", label="alice",
        properties={"agent_id": AGENT, "category": "proper_noun"},
    ))


async def _mentioning(storage, raw, text, *, recorded_at):
    """A live message of ``AGENT`` with a ``mentions`` edge to ``CONCEPT``."""
    row_id = await storage.add_conversation("user", text)
    node_id = f"message:{AGENT}:{row_id}"
    await raw.graph.add_node(GraphNode(
        node_id=node_id, node_type="message", label=f"Message {row_id}",
        properties={"message_id": str(row_id), "created_at": _stamp(row_id)},
    ))
    properties = None if recorded_at is None else {LINK_ORDER_PROPERTY: recorded_at}
    await raw.graph.add_edge(node_id, CONCEPT, MENTIONS_EDGE, properties=properties)
    return row_id, node_id


def _link_order(edges):
    """The order the read promises, computed in Python: by code point."""
    edges = list(edges)

    def stamp(edge):
        value = (edge.properties or {}).get(LINK_ORDER_PROPERTY)
        return value if isinstance(value, str) else None

    stamped = sorted(
        (edge for edge in edges if stamp(edge) is not None), key=lambda e: e.source_id
    )
    stamped.sort(key=stamp, reverse=True)
    unstamped = sorted(
        (edge for edge in edges if stamp(edge) is None), key=lambda e: e.source_id
    )
    return [edge.source_id for edge in stamped + unstamped]


async def _linked(storage, raw, **kwargs):
    return await read_linked_page(
        storage=storage,
        registry_db=raw.db,
        agent_id=AGENT,
        node_type="message",
        edge_label=MENTIONS_EDGE,
        target_id=CONCEPT,
        conversation_store=raw.conversation,
        **kwargs,
    )


async def _every_edge_page(graph, limit, **kwargs):
    seen, after, pages = [], None, 0
    while True:
        page = await graph.query_in_edges(
            CONCEPT, MENTIONS_EDGE, order_property=LINK_ORDER_PROPERTY,
            limit=limit, after=after, **kwargs,
        )
        pages += 1
        seen.extend(page)
        if len(page) < limit:
            return seen, pages
        after = EdgePagePosition.after(page[-1], LINK_ORDER_PROPERTY)


async def test_in_edge_pages_read_every_edge_once_in_code_point_order(stores):
    """The edge keyset is total and agrees with Python's order on both backends.

    Ties, unstamped edges and a stamp that is not a string are where a keyset
    that is not total repeats or skips an edge. The source ids differ only in
    case and punctuation, which a PostgreSQL database collation such as
    ``en_US.utf8`` orders differently from code point, so a keyset compared
    under it would not match the order the cursor was cut in. Edges of
    another label, into another node, or owned by another agent are not read.
    """
    _, raw = stores
    graph = raw.graph
    await _concept(raw)
    stamps = ["2026-07-02T00:00:00+00:00", "2026-07-01T00:00:00+00:00", None, 7]
    suffixes = ["A-1", "a-1", "A_1", "ab1", "B", "b", "a", "Z9", "z-", "_x", "-y"]
    # Inserted out of order, so storage order cannot stand in for the order.
    for n, suffix in sorted(enumerate(suffixes), key=lambda item: (item[0] * 7) % 11):
        node_id = f"src:{AGENT}:{suffix}"
        await graph.add_node(GraphNode(node_id=node_id, node_type="src", label=suffix,
                                       properties={"agent_id": AGENT}))
        stamp = stamps[n % len(stamps)]
        await graph.add_edge(node_id, CONCEPT, MENTIONS_EDGE,
                             properties={LINK_ORDER_PROPERTY: stamp, "n": n})
        await graph.add_edge(node_id, CONCEPT, "knows", properties={LINK_ORDER_PROPERTY: stamp})
    await graph.add_node(GraphNode(node_id=f"concept:{AGENT}:bob", node_type="concept",
                                   label="bob", properties={"agent_id": AGENT}))
    await graph.add_edge(f"src:{AGENT}:a", f"concept:{AGENT}:bob", MENTIONS_EDGE)
    other = AsyncGraphStore(raw.db, agent_id=OTHER)
    await other.add_node(GraphNode(node_id=f"src:{OTHER}:theirs", node_type="src",
                                   label="theirs", properties={"agent_id": OTHER}))
    await other.add_trusted_cross_agent_edge(f"src:{OTHER}:theirs", CONCEPT, MENTIONS_EDGE)

    expected = _link_order(
        edge for edge in await graph.get_edges(CONCEPT, direction="in")
        if edge.label == MENTIONS_EDGE
    )
    assert len(expected) == len(suffixes)
    whole = await graph.query_in_edges(
        CONCEPT, MENTIONS_EDGE, order_property=LINK_ORDER_PROPERTY, limit=100
    )
    assert [edge.source_id for edge in whole] == expected
    for limit in (1, 2, 3, 4):
        seen, _ = await _every_edge_page(graph, limit)
        assert [edge.source_id for edge in seen] == expected, limit
    # The edge's own properties come back as written.
    assert {edge.properties["n"] for edge in whole} == set(range(len(suffixes)))


async def test_in_edge_read_refuses_what_it_cannot_order(stores):
    _, raw = stores
    with pytest.raises(ValueError, match="order_property"):
        await raw.graph.query_in_edges(
            CONCEPT, MENTIONS_EDGE, order_property="recorded_at') OR 1=1 --", limit=1
        )
    with pytest.raises(ValueError, match="limit"):
        await raw.graph.query_in_edges(
            CONCEPT, MENTIONS_EDGE, order_property=LINK_ORDER_PROPERTY, limit=True
        )
    with pytest.raises(ValueError, match="target_id"):
        await raw.graph.query_in_edges(
            "", MENTIONS_EDGE, order_property=LINK_ORDER_PROPERTY, limit=1
        )


async def test_a_linked_read_pages_past_its_node_chunk_with_no_gaps(stores, monkeypatch):
    """More in-edges than a node chunk, paged: every live message once, in order.

    The node chunk is cut to 4 ids, so each batch's nodes take several
    queries. 40 messages mention the concept, with tied and absent stamps,
    and every third is in Trash. Pages of 7 concatenate to the live messages
    in link order with nothing repeated or skipped, and the withheld counts
    account for the rest. No read loads the concept's edges whole, no edge
    query asks for more than one batch and one more edge, and no node query
    binds more than a chunk of ids.
    """
    storage, raw = stores
    await _concept(raw)
    made = []
    for n in range(40):
        recorded_at = None if n % 6 == 0 else _stamp(n // 3)
        made.append(await _mentioning(storage, raw, f"alice {n}", recorded_at=recorded_at))
    trashed = set()
    for row_id, node_id in made[::3]:
        assert await storage.delete_conversation_message(row_id, AGENT) is True
        trashed.add(node_id)
    order = _link_order(await raw.graph.get_edges(CONCEPT, direction="in"))
    live = [node_id for node_id in order if node_id not in trashed]

    monkeypatch.setattr(registered_recall, "MAX_NODE_IDS_PER_QUERY", 4)
    edge_limits, id_lists = [], []
    original_edges = AsyncGraphStore.query_in_edges
    original_nodes = AsyncGraphStore.query_nodes_by_type_and_property

    async def recording_edges(self, *args, **kwargs):
        edge_limits.append(kwargs["limit"])
        return await original_edges(self, *args, **kwargs)

    async def recording_nodes(self, node_type, filters=None, **kwargs):
        id_lists.append(kwargs.get("node_ids"))
        return await original_nodes(self, node_type, filters, **kwargs)

    async def no_whole_load(self, *args, **kwargs):
        raise AssertionError("the linked read loaded every edge of the concept")

    monkeypatch.setattr(AsyncGraphStore, "query_in_edges", recording_edges)
    monkeypatch.setattr(AsyncGraphStore, "query_nodes_by_type_and_property", recording_nodes)
    monkeypatch.setattr(AsyncGraphStore, "get_edges", no_whole_load)

    seen, withheld, cursor, pages = [], 0, None, 0
    while True:
        page = await _linked(storage, raw, limit=7, cursor=cursor)
        pages += 1
        seen.extend(row.node.node_id for row in page.rows)
        assert all(row.edge.target_id == CONCEPT for row in page.rows)
        assert set(page.withheld) <= {"source_trashed"}
        withheld += sum(page.withheld.values())
        cursor = page.next_cursor
        if cursor is None:
            break
        assert len(page.rows) == 7, "only the last page is short"

    assert seen == live
    assert len(seen) == len(set(seen))
    assert withheld == len(trashed)
    assert len(seen) + withheld == len(made)
    assert pages == -(-len(live) // 7)
    assert max(edge_limits) == MAX_PAGE_SIZE + 1
    assert id_lists and all(0 < len(ids) <= 4 for ids in id_lists)


async def _bulk_mentions(raw, count):
    """``count`` message nodes of ``AGENT`` mentioning ``CONCEPT``, inserted in bulk.

    No conversation row stands behind them, so the read withholds each one
    as ``source_trashed``; what is under test is that reading them errors on
    no backend. Their edges are stamped older than any live message's.
    """
    node_ids = [f"message:{AGENT}:{1_000_000 + n}" for n in range(count)]
    await raw.db.execute_many(
        "INSERT INTO graph_nodes (node_id, node_type, label, properties) VALUES (?, ?, ?, ?)",
        [(node_id, "message", node_id, json.dumps({"message_id": node_id.rsplit(":", 1)[1]}))
         for node_id in node_ids],
    )
    await raw.db.execute_many(
        "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
        [(node_id, AGENT) for node_id in node_ids],
    )
    await raw.db.execute_many(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        [(node_id, CONCEPT, MENTIONS_EDGE,
          json.dumps({LINK_ORDER_PROPERTY: f"2025-01-01T00:00:00.{n:06d}+00:00"}))
         for n, node_id in enumerate(node_ids)],
    )
    await raw.db.execute_many(
        "INSERT INTO graph_edge_owners (source_id, target_id, label, agent_id) "
        "VALUES (?, ?, ?, ?)",
        [(node_id, CONCEPT, MENTIONS_EDGE, AGENT) for node_id in node_ids],
    )
    return node_ids


async def test_a_parameter_limit_sized_concept_pages_without_error(stores, monkeypatch):
    """A concept mentioned more times than a statement can bind still pages.

    33,000 in-edges, past SQLite's 32,766 and asyncpg's 32,767 bound
    parameters. Every statement the read runs binds a handful of parameters
    and a chunk of ids at most, and returns no more than a batch of edges.
    The live messages come first; the page then fills past withheld ones for
    its five bounded batches and says it stopped short, and its cursor
    continues where it stopped. The store refuses one ``IN`` list over the
    cap before any SQL instead of failing at the backend's limit, and the
    chunked fetch returns every node.
    """
    storage, raw = stores
    await _concept(raw)
    live = [
        (await _mentioning(storage, raw, f"alice {n}", recorded_at=_stamp(n)))[1]
        for n in range(3)
    ]
    bulk = await _bulk_mentions(raw, PARAMETER_LIMIT_EDGES)

    bound, returned = [], []
    original_fetchall = raw.db.fetchall

    async def recording_fetchall(sql, params=(), *args, **kwargs):
        rows = await original_fetchall(sql, params, *args, **kwargs)
        bound.append(len(params or ()))
        if "FROM graph_edges" in sql:
            returned.append(len(rows))
        return rows

    monkeypatch.setattr(raw.db, "fetchall", recording_fetchall)

    first = await _linked(storage, raw, limit=MAX_PAGE_SIZE)
    assert [row.node.node_id for row in first.rows] == list(reversed(live))
    assert first.withheld == {"source_trashed": MAX_SCAN_QUERIES * MAX_PAGE_SIZE - len(live)}
    assert first.stopped_short and first.next_cursor
    second = await _linked(storage, raw, limit=MAX_PAGE_SIZE, cursor=first.next_cursor)
    assert second.rows == ()
    assert second.withheld == {"source_trashed": MAX_SCAN_QUERIES * MAX_PAGE_SIZE}
    assert second.next_cursor

    assert bound and max(bound) <= MAX_NODE_IDS_PER_QUERY + 16
    assert returned and max(returned) <= MAX_PAGE_SIZE + 1

    seen, pages = await _every_edge_page(raw.graph, 5_000)
    assert pages == -(-(PARAMETER_LIMIT_EDGES + len(live) + 1) // 5_000)
    assert [edge.source_id for edge in seen] == list(reversed(live)) + list(reversed(bulk))

    with pytest.raises(ValueError, match="chunks"):
        await raw.graph.query_nodes_by_type_and_property(
            "message", node_ids=bulk, order_by_created=False
        )
    found = await registered_recall._linked_nodes(raw.graph, "message", {}, bulk)
    assert sorted(found) == sorted(bulk)
