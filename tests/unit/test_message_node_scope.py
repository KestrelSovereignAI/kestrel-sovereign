"""A ``message`` graph node is scoped by owner, id and liveness only (rv-4255-1).

Architect ruling rv-4255-1 (#4255) retires ``properties.agent_id`` as a scope
carrier for ``message`` nodes instead of backfilling it. Every read of the
type scopes by the owner table the bound graph store applies, the exact id
``message:{agent_id}:{row}``, and whether that conversation row is live. The
property stays where writers put it, descriptive only: no read filters on it
or checks it, so it can neither widen nor narrow a read.

C1 and C2 of the audit au-batch-11-28-1 pin the id match: the agent part of
an id is compared whole, never as a prefix, because one DID can begin with
another (``did:web:example.com`` and ``did:web:example.com:user:alice``).

Every test runs against a real SQLite agent store behind the real
``PrivacyEnforcingStorage``, because the owner table, the id, and the
conversation row's Trash state live in those layers.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import pytest

from kestrel_sovereign.features import registered_recall
from kestrel_sovereign.features.registered_recall import (
    RecallRefused,
    read_linked_page,
    read_node,
    read_page,
    scoped_id_suffix,
)
from kestrel_sovereign.storage.async_graph_store import GraphNode
from tests.utils.recall_storage import governed_storage

AGENT = "did:test:message-scope-agent"
OTHER = "did:test:message-scope-other"

#: Two agents whose DIDs are a prefix of one another (C2, au-batch-11-28-1).
DID_A = "did:web:example.com"
DID_B = "did:web:example.com:user:alice"

CONCEPT = f"concept:{AGENT}:alice"

_EPOCH = datetime(2026, 7, 1, tzinfo=timezone.utc)

#: A JSON path to ``properties.agent_id`` in SQL or a bound parameter, on
#: either backend: ``$.agent_id`` or ``$."agent_id"`` (SQLite ``json_extract``)
#: and ``->>'agent_id'`` or ``->'agent_id'`` (PostgreSQL).
_AGENT_ID_JSON_PATH = re.compile(r"""\$\.\s*"?agent_id|->>?\s*'agent_id'""")

_ABSENT = object()

#: What a message node's ``properties.agent_id`` can hold. A read that consults
#: it (rv-4255-1 forbids it) would drop at least one of these.
_PROPERTY_VARIANTS = {
    "absent, as before #2649": _ABSENT,
    "the reading agent": AGENT,
    "another agent": OTHER,
    "empty": "",
    "null": None,
    "not a string": 7,
}


@pytest.fixture
async def stores(tmp_path):
    async with governed_storage(str(tmp_path / "kestrel.db"), AGENT) as pair:
        yield pair


def _stamp(row_id):
    # Later rows are newer, so the newest message has the highest id.
    return (_EPOCH + timedelta(minutes=row_id)).isoformat()


def _properties(row_id, agent_id=_ABSENT):
    properties = {"message_id": str(row_id), "created_at": _stamp(row_id)}
    if agent_id is not _ABSENT:
        properties["agent_id"] = agent_id
    return properties


async def _bound_message(storage, raw, agent_id, text):
    """A live conversation row and its message node, as the bound linker writes it."""
    row_id = await storage.add_conversation("user", text)
    node_id = f"message:{agent_id}:{row_id}"
    await raw.graph.add_node(GraphNode(
        node_id=node_id,
        node_type="message",
        label=f"Message {row_id}",
        properties=_properties(row_id, agent_id),
    ))
    return row_id, node_id


async def _insert_node(raw, node_id, properties, *, owners):
    """A message node and its owner rows as written, bypassing the bound writer.

    The bound store refuses a node whose ``properties.agent_id`` names another
    agent, so a row that disagrees with its owner is inserted directly.
    """
    await raw.db.execute(
        "INSERT INTO graph_nodes (node_id, node_type, label, properties) VALUES (?, ?, ?, ?)",
        (node_id, "message", node_id, json.dumps(properties)),
    )
    for owner in owners:
        await raw.db.execute(
            "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
            (node_id, owner),
        )


async def _page(storage, raw, agent_id, **kwargs):
    return await read_page(
        storage=storage,
        registry_db=raw.db,
        agent_id=agent_id,
        node_types=("message",),
        conversation_store=raw.conversation,
        limit=200,
        **kwargs,
    )


async def _lookup(storage, raw, agent_id, node_id):
    return await read_node(
        storage=storage,
        registry_db=raw.db,
        agent_id=agent_id,
        node_type="message",
        node_id=node_id,
        conversation_store=raw.conversation,
    )


async def _linked(storage, raw, agent_id, target_id):
    return await read_linked_page(
        storage=storage,
        registry_db=raw.db,
        agent_id=agent_id,
        node_type="message",
        edge_label="mentions",
        target_id=target_id,
        conversation_store=raw.conversation,
        limit=200,
    )


def _page_ids(page):
    return [row.node.node_id for row in page.rows]


# ---------------------------------------------------------------------------
# C1: the agent part of a message id is compared whole
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "agent_id, node_id, expected",
    [
        (DID_A, f"message:{DID_A}:7", "7"),
        (DID_B, f"message:{DID_B}:7", "7"),
        # B's id begins with A's prefix; it is B's row 7, never A's "user:alice:7".
        (DID_A, f"message:{DID_B}:7", None),
        (DID_B, f"message:{DID_A}:7", None),
        # A suffix holding ":" names a longer agent, so it is no row of A's.
        (DID_A, f"message:{DID_A}:7:8", None),
        # An empty suffix, or no separator after the agent.
        (DID_A, f"message:{DID_A}:", None),
        (DID_A, f"message:{DID_A}", None),
        # Another type, a near-miss type, a different case: compared exactly.
        (DID_A, f"concept:{DID_A}:7", None),
        (DID_A, f"messages:{DID_A}:7", None),
        (DID_A, "message:did:web:EXAMPLE.com:7", None),
        # Not a LIKE pattern: SQL wildcards in the agent part match nothing else.
        ("did:web:%", f"message:{DID_A}:7", None),
        ("did:web:example_com", f"message:{DID_A}:7", None),
        # Not an id, or no agent.
        (DID_A, None, None),
        (DID_A, 7, None),
        ("", "message::7", None),
    ],
)
def test_scoped_id_suffix_compares_the_agent_part_whole(agent_id, node_id, expected):
    """C1 (au-batch-11-28-1): ``message:`` + A + ``:`` + s, s non-empty, no ``:``."""
    assert scoped_id_suffix("message", agent_id, node_id) == expected


def test_an_id_names_at_most_one_agent():
    """Whatever the id, at most one of two prefix-related DIDs can own it."""
    for node_id in (
        f"message:{DID_A}:7",
        f"message:{DID_B}:7",
        f"message:{DID_A}:user:7",
        f"message:{DID_B}:7:8",
    ):
        owners = [
            agent for agent in (DID_A, DID_B, f"{DID_A}:user")
            if scoped_id_suffix("message", agent, node_id) is not None
        ]
        assert len(owners) <= 1, (node_id, owners)


# ---------------------------------------------------------------------------
# C2: a DID that begins with another agent's DID never crosses
# ---------------------------------------------------------------------------


async def test_a_did_prefixing_another_agents_did_never_crosses(tmp_path):
    """C2 (au-batch-11-28-1), on the paged read and ``read_node``.

    A is ``did:web:example.com`` and B is ``did:web:example.com:user:alice``,
    so B's message ids begin with A's ``message:did:web:example.com:``. Each
    agent's read returns its own message and never the other's: first with
    the owner table as written, then with owner rows naming both agents on
    both nodes, so the id alone has to decide. The other agent's node is
    withheld as ``foreign``: it fails the scope check, and its suffix is
    never read as a row of the reader's.
    """
    path = str(tmp_path / "kestrel.db")
    async with governed_storage(path, DID_A) as (a, a_raw), governed_storage(path, DID_B) as (
        b,
        b_raw,
    ):
        _, a_node = await _bound_message(a, a_raw, DID_A, "A's message")
        _, b_node = await _bound_message(b, b_raw, DID_B, "B's message")
        assert b_node.startswith(f"message:{DID_A}:"), "the case under test"
        readers = (
            (a, a_raw, DID_A, a_node, b_node),
            (b, b_raw, DID_B, b_node, a_node),
        )

        for storage, raw, agent_id, own, other in readers:
            page = await _page(storage, raw, agent_id)
            assert _page_ids(page) == [own], agent_id
            assert page.withheld == {}, agent_id
            assert (await _lookup(storage, raw, agent_id, own)).row is not None, agent_id
            lookup = await _lookup(storage, raw, agent_id, other)
            assert lookup.row is None and lookup.missing == "not_found", agent_id

        # A mis-written owner row on each side: now the id alone decides.
        await _add_owner(a_raw, b_node, DID_A)
        await _add_owner(a_raw, a_node, DID_B)

        for storage, raw, agent_id, own, other in readers:
            assert await raw.graph.get_node(other) is not None, "owned here too"
            page = await _page(storage, raw, agent_id)
            assert _page_ids(page) == [own], agent_id
            assert page.withheld == {"foreign": 1}, agent_id
            lookup = await _lookup(storage, raw, agent_id, other)
            assert lookup.row is None and lookup.missing == "foreign", agent_id
            assert (await _lookup(storage, raw, agent_id, own)).row is not None, agent_id


async def _add_owner(raw, node_id, agent_id):
    await raw.db.execute(
        "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
        (node_id, agent_id),
    )


# ---------------------------------------------------------------------------
# rv-4255-1: the property neither admits, widens nor survives liveness
# ---------------------------------------------------------------------------


async def test_a_message_node_without_the_property_is_returned_by_both_reads(stores):
    """A node shaped like one written before #2649 (e9f7ad965): no ``agent_id``."""
    storage, raw = stores
    row_id = await storage.add_conversation("user", "before the property")
    node_id = f"message:{AGENT}:{row_id}"
    await raw.graph.add_node(GraphNode(
        node_id=node_id, node_type="message", label=f"Message {row_id}",
        properties={"message_id": str(row_id), "created_at": _stamp(row_id)},
    ))
    assert "agent_id" not in (await raw.graph.get_node(node_id)).properties

    page = await _page(storage, raw, AGENT)
    lookup = await _lookup(storage, raw, AGENT, node_id)

    assert _page_ids(page) == [node_id]
    assert page.withheld == {}
    assert lookup.row is not None and lookup.row.node.node_id == node_id


async def test_the_property_cannot_widen_a_message_read(stores):
    """``properties.agent_id`` naming the reader does not admit a row it does not own.

    One node carries another agent's id but is owned here and names this
    agent in its property; one carries this agent's id and names it, but
    another agent owns it. Neither is returned, by the paged read or by
    ``read_node``, though both name the reader in the property.
    """
    storage, raw = stores
    _, mine = await _bound_message(storage, raw, AGENT, "mine")
    row_id = await storage.add_conversation("user", "a live row of mine")
    other_prefix = f"message:{OTHER}:{row_id}"
    await _insert_node(raw, other_prefix, _properties(row_id, AGENT), owners=(AGENT,))
    row_id = await storage.add_conversation("user", "another live row of mine")
    other_owner = f"message:{AGENT}:{row_id}"
    await _insert_node(raw, other_owner, _properties(row_id, AGENT), owners=(OTHER,))

    page = await _page(storage, raw, AGENT)
    by_prefix = await _lookup(storage, raw, AGENT, other_prefix)
    by_owner = await _lookup(storage, raw, AGENT, other_owner)

    assert _page_ids(page) == [mine]
    assert page.withheld == {"foreign": 1}, "the owner table never returns the other"
    assert by_prefix.row is None and by_prefix.missing == "foreign"
    assert by_owner.row is None and by_owner.missing == "not_found"


async def test_a_trashed_message_is_excluded_whatever_its_property(stores):
    """Liveness is checked on top of scope; a property naming the reader does not lift it."""
    storage, raw = stores
    _, kept = await _bound_message(storage, raw, AGENT, "kept")
    trashed_row, trashed = await _bound_message(storage, raw, AGENT, "trashed")
    assert (await raw.graph.get_node(trashed)).properties["agent_id"] == AGENT

    assert await storage.delete_conversation_message(trashed_row, AGENT) is True

    page = await _page(storage, raw, AGENT)
    lookup = await _lookup(storage, raw, AGENT, trashed)
    assert _page_ids(page) == [kept]
    assert page.withheld == {"source_trashed": 1}
    assert lookup.row is None and lookup.missing == "source_trashed"


# ---------------------------------------------------------------------------
# Guard: no message read path consults properties.agent_id
# ---------------------------------------------------------------------------


class _ReadRecordingProperties(dict):
    """A node's properties that note every key a reader looks up."""

    def __init__(self, data, reads):
        super().__init__(data)
        self._reads = reads

    def get(self, key, default=None):
        self._reads.append(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self._reads.append(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        self._reads.append(key)
        return super().__contains__(key)


def _record_property_reads(monkeypatch, graph):
    """Wrap the bound store's node reads so every property lookup is noted."""
    reads = []

    def recording(node):
        if node is None:
            return None
        return GraphNode(
            node_id=node.node_id,
            node_type=node.node_type,
            label=node.label,
            properties=_ReadRecordingProperties(node.properties or {}, reads),
        )

    for name in ("get_node", "query_nodes_by_type_and_property", "get_nodes_by_type"):
        original = getattr(graph, name)

        async def wrapped(*args, _original=original, **kwargs):
            result = await _original(*args, **kwargs)
            if isinstance(result, list):
                return [recording(node) for node in result]
            return recording(result)

        monkeypatch.setattr(graph, name, wrapped)
    return reads


def _record_sql(monkeypatch, db):
    """Note every statement the agent database is asked to run, with its parameters."""
    statements = []
    for name in ("execute", "fetchone", "fetchall"):
        original = getattr(db, name)

        async def wrapped(sql, *args, _original=original, **kwargs):
            params = args[0] if args else kwargs.get("params", ())
            statements.append(" ".join([sql, *(str(param) for param in params or ())]))
            return await _original(sql, *args, **kwargs)

        monkeypatch.setattr(db, name, wrapped)
    return statements


async def _variant_messages(storage, raw):
    """One owned, live message of this agent per :data:`_PROPERTY_VARIANTS`.

    Each mentions :data:`CONCEPT`, so the linked read reaches it too.
    """
    await raw.graph.add_node(GraphNode(
        node_id=CONCEPT, node_type="concept", label="alice",
        properties={"agent_id": AGENT, "category": "proper_noun"},
    ))
    made = {}
    for name, value in _PROPERTY_VARIANTS.items():
        row_id = await storage.add_conversation("user", f"property {name}")
        node_id = f"message:{AGENT}:{row_id}"
        await _insert_node(raw, node_id, _properties(row_id, value), owners=(AGENT,))
        await raw.graph.add_edge(
            node_id, CONCEPT, "mentions", properties={"recorded_at": _stamp(row_id)}
        )
        made[name] = node_id
    return made


async def test_no_message_read_path_consults_the_agent_id_property(stores, monkeypatch):
    """rv-4255-1 (3): fails if a message read filters on ``properties.agent_id``.

    Each of this agent's owned, live messages carries a different value of
    the property: none, this agent, another agent, empty, null, a number.
    The paged read, ``read_node`` and the linked read (``recall_interactions``)
    each return every one of them, so a read that filtered on the property
    would drop one. The test also notes every property each read looks up
    on a node and every SQL statement it runs, and neither names
    ``agent_id``: a read that consulted the property without changing this
    result fails too.
    """
    storage, raw = stores
    made = await _variant_messages(storage, raw)
    newest_first = list(reversed(made.values()))
    reads = _record_property_reads(monkeypatch, raw.graph)
    assert raw.graph.db is raw.db
    statements = _record_sql(monkeypatch, raw.db)
    seen = {}

    async def observed(path, read):
        reads.clear()
        statements.clear()
        result = await read
        # Each path's own lookups and SQL were seen, so an empty record below
        # cannot mean the recorder missed the path.
        assert reads, f"{path}: the recorder saw no property lookup"
        assert statements, f"{path}: the recorder saw no SQL"
        seen[path] = (list(reads), list(statements))
        return result

    page = await observed("read_page", _page(storage, raw, AGENT))
    lookups = {
        name: await observed(f"read_node {name}", _lookup(storage, raw, AGENT, node_id))
        for name, node_id in made.items()
    }
    linked = await observed("read_linked_page", _linked(storage, raw, AGENT, CONCEPT))

    assert _page_ids(page) == newest_first
    assert page.withheld == {}
    for name, lookup in lookups.items():
        assert lookup.row is not None, (name, lookup.missing)
        assert lookup.row.node.node_id == made[name]
    assert _page_ids(linked) == newest_first
    assert linked.withheld == {}
    for path, (path_reads, path_statements) in seen.items():
        assert "agent_id" not in path_reads, path
        assert not [sql for sql in path_statements if _AGENT_ID_JSON_PATH.search(sql)], path


def test_a_message_read_pushes_no_agent_id_filter():
    """The SQL filter set the paged read and ``read_node`` check holds no property."""
    declaration = registered_recall._SERVED["message"]
    for include_retired in (False, True):
        assert registered_recall._sql_filters(AGENT, declaration, include_retired) == {}


async def test_a_message_read_cannot_be_narrowed_by_the_property(stores):
    """A caller cannot reintroduce the retired carrier as a narrowing filter."""
    storage, raw = stores
    await _bound_message(storage, raw, AGENT, "mine")

    with pytest.raises(RecallRefused) as refused:
        await _page(storage, raw, AGENT, filters={"agent_id": AGENT})

    assert refused.value.reason == "bad_request"
    assert "descriptive only" in str(refused.value)
    narrowed = await _page(storage, raw, AGENT, filters={"message_id": "no such message"})
    assert narrowed.rows == ()


async def test_the_graph_store_does_not_scope_message_nodes_by_the_property(stores):
    """The owner table scopes every graph-store read of a message node, not the property.

    Through the bound ``AsyncGraphStore`` and both privacy-wrapper surfaces
    over it (``PrivacyEnforcingStorage.get_node`` / ``get_nodes_by_type`` and
    the ``.graph`` view), every message this agent owns is returned whatever
    its ``properties.agent_id`` holds, and a message another agent owns is
    not, though its property names this agent.
    """
    storage, raw = stores
    made = await _variant_messages(storage, raw)
    row_id = await storage.add_conversation("user", "a row whose node another agent owns")
    foreign = f"message:{AGENT}:{row_id}"
    await _insert_node(raw, foreign, _properties(row_id, AGENT), owners=(OTHER,))
    owned = set(made.values())

    readers = {
        "AsyncGraphStore": raw.graph,
        "PrivacyEnforcingStorage": storage,
        "PrivacyEnforcingStorage.graph": storage.graph,
    }
    for name, reader in readers.items():
        by_type = {node.node_id for node in await reader.get_nodes_by_type("message")}
        assert by_type == owned, name
        for node_id in owned:
            assert (await reader.get_node(node_id)) is not None, (name, node_id)
        assert await reader.get_node(foreign) is None, name
    for name, graph in (("AsyncGraphStore", raw.graph), ("graph view", storage.graph)):
        queried = await graph.query_nodes_by_type_and_property("message", limit=200)
        assert {node.node_id for node in queried} == owned, name
