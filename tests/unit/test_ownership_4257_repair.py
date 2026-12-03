"""DID-safe graph ownership: the backfill matcher and the #4257 repair.

Node ids are ``{family}:{agent}:{suffix}`` and a DID holds colons. With
A = ``did:test:a`` and B = ``did:test:a:b``, B's ``message:did:test:a:b:7``
begins with A's ``message:did:test:a:``, so the old prefix loop in
``_backfill_graph_ownership`` could give A an owner row for B's node, and
``AsyncGraphStore.get_node`` trusts the owner table alone.

Every case runs on SQLite and on PostgreSQL (``native_a2a_backend_factory``).
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager

import pytest

from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    ExecutionCommitOutcomeError,
    is_execution_control_error,
)
from kestrel_sovereign.features import registered_recall
from kestrel_sovereign.features.health.checks import check_ownership_repair
from kestrel_sovereign.storage import async_database
from kestrel_sovereign.storage.async_database import (
    OWNERSHIP_4257_PENDING_LOG,
    OWNERSHIP_4257_REPAIR,
    AsyncDatabase,
    OwnershipRepairError,
    sqlite_ownership_repair_key,
)
from kestrel_sovereign.storage.db import QueryError
from kestrel_sovereign.storage.node_scope import (
    SCOPED_ID_PREFIXES,
    scoped_id_sql,
    scoped_id_suffix,
)
from tests.utils.recall_storage import open_governed_storage

A = "did:test:a"
B = "did:test:a:b"
PKH = "did:pkh:eip155:1:0x" + "ab" * 20
HEX = "0123456789abcdef"
DIGITS = "20261130120000"

_ABSENT = object()


@pytest.fixture(autouse=True)
def _repair_guard(monkeypatch):
    """Each test sees an empty per-process guard, and leaves none behind."""
    monkeypatch.setenv("KESTREL_DATA_KEY", "test-master-key-32-bytes-fixed--")
    monkeypatch.setattr(async_database, "_OWNERSHIP_REPAIR_ATTEMPTS", {})


@pytest.fixture
async def open_database(native_a2a_backend_factory):
    """Open AsyncDatabase handles on one disposable database (``_init_schema`` ran)."""
    opened = []

    async def open_():
        backend = native_a2a_backend_factory()
        await backend.connect()
        db = await AsyncDatabase.from_connected_backend(backend)
        opened.append(db)
        return db

    yield open_
    for db in reversed(opened):
        await db.close()


@pytest.fixture
async def open_store(native_a2a_backend_factory):
    """Open ``(PrivacyEnforcingStorage, AsyncStorage)`` bound to an agent."""
    opened = []

    async def open_(agent_id):
        wrapper, raw = await open_governed_storage(
            None, agent_id, backend=native_a2a_backend_factory()
        )
        opened.append(raw)
        return wrapper, raw

    yield open_
    for raw in reversed(opened):
        await raw.close()


# ---------------------------------------------------------------------------
# seeding and reading
# ---------------------------------------------------------------------------


async def _node(db, node_id, node_type="concept", tag=_ABSENT):
    properties = {} if tag is _ABSENT else {"agent_id": tag}
    await db.execute(
        "INSERT INTO graph_nodes (node_id, node_type, label, properties) "
        "VALUES (?, ?, ?, ?)",
        (node_id, node_type, node_id, json.dumps(properties)),
    )


async def _root(db, did):
    await _node(db, did, "agent")


async def _own(db, node_id, *agents):
    for agent in agents:
        await db.execute(
            "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
            (node_id, agent),
        )


async def _edge(db, source, target, label="mentions", owners=()):
    await db.execute(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) "
        "VALUES (?, ?, ?, '{}')",
        (source, target, label),
    )
    for owner in owners:
        await db.execute(
            "INSERT INTO graph_edge_owners (source_id, target_id, label, agent_id) "
            "VALUES (?, ?, ?, ?)",
            (source, target, label, owner),
        )


async def _node_owners(db):
    rows = await db.fetchall("SELECT node_id, agent_id FROM graph_node_owners")
    return {tuple(row) for row in rows}


async def _owners_of(db, node_id):
    rows = await db.fetchall(
        "SELECT agent_id FROM graph_node_owners WHERE node_id = ?", (node_id,)
    )
    return {row[0] for row in rows}


async def _edge_owners(db):
    rows = await db.fetchall(
        "SELECT source_id, target_id, label, agent_id FROM graph_edge_owners"
    )
    return {tuple(row) for row in rows}


async def _ledger(db):
    rows = await db.fetchall(
        "SELECT repair, action, kind, rule, node_id, source_id, target_id, label, "
        "agent_id, decided_by FROM ownership_repair_ledger"
    )
    return {tuple(row) for row in rows}


async def _marker(db):
    return await db._backfill_completed(OWNERSHIP_4257_REPAIR)


async def _repair(db):
    """Run the repair again on what the test seeded, as a fresh boot would."""
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )
    return await db._repair_ownership_4257()


async def _rerun_backfill(db):
    await db.execute("DELETE FROM graph_edge_owners WHERE source_id IS NOT NULL")
    await db.execute("DELETE FROM graph_node_owners WHERE node_id IS NOT NULL")
    await db._backfill_graph_ownership()


def _removed_node(rule, node_id, owner, decided_by):
    return (OWNERSHIP_4257_REPAIR, "removed", "node", rule, node_id, None, None,
            None, owner, decided_by)


def _edge_row(action, rule, source, target, label, owner, decided_by):
    return (OWNERSHIP_4257_REPAIR, action, "edge", rule, None, source, target,
            label, owner, decided_by)


# ---------------------------------------------------------------------------
# M1: the SQL twin and scoped_id_suffix agree
# ---------------------------------------------------------------------------


_M1_IDS = [
    (A, "message:did:test:a:7"),
    (B, "message:did:test:a:b:7"),
    (A, "message:did:test:a:b:7"),
    (B, "message:did:test:a:7"),
    (A, "message:did:test:a:"),
    (A, "message:did:test:a"),
    (A, "message:did:test:a:7:8"),
    (A, "concept:did:test:a:x:y"),
    (A, "concept:did:test:a:x"),
    (A, "decision:did:test:a:strategy:" + HEX),
    (A, "action:did:test:a:" + HEX),
    (A, "graduation:did:test:a:" + DIGITS),
    (A, "messages:did:test:a:7"),
    (A, "message:DID:TEST:A:7"),
    ("did:test:%", "message:did:test:a:7"),
    ("did:test:_", "message:did:test:a:7"),
    ("did:test:%", "message:did:test:%:7"),
    ("did:te_t:a", "message:did:test:a:7"),
    ("did:te_t:a", "message:did:te_t:a:7"),
    ("", "message::7"),
    (PKH, f"message:{PKH}:7"),
    (PKH, f"concept:{PKH}:x:y"),
]


async def test_m1_the_sql_twin_agrees_with_scoped_id_suffix(open_database):
    db = await open_database()
    await db.execute("CREATE TABLE m1_ids (agent_id TEXT, node_id TEXT)")
    for agent_id, node_id in _M1_IDS:
        await db.execute(
            "INSERT INTO m1_ids (agent_id, node_id) VALUES (?, ?)", (agent_id, node_id)
        )
    for prefix in SCOPED_ID_PREFIXES:
        twin = scoped_id_sql(
            db.backend_type, node_id="m.node_id", prefix=prefix, agent_id="m.agent_id"
        )
        rows = await db.fetchall(
            f"SELECT m.agent_id, m.node_id, CASE WHEN {twin} THEN 1 ELSE 0 END "
            "FROM m1_ids m"
        )
        assert len(rows) == len(_M1_IDS)
        for agent_id, node_id, matched in rows:
            expected = scoped_id_suffix(prefix[:-1], agent_id, node_id) is not None
            assert bool(matched) is expected, (prefix, agent_id, node_id)
    # The table exercises both answers for the families it names.
    assert any(scoped_id_suffix("message", a, n) for a, n in _M1_IDS)


def test_registered_recall_imports_the_one_matcher():
    assert registered_recall.scoped_id_suffix is scoped_id_suffix


def test_the_twin_refuses_a_prefix_that_is_not_an_id_family():
    with pytest.raises(ValueError):
        scoped_id_sql("sqlite", node_id="n", prefix="x' OR '1", agent_id="a")


# ---------------------------------------------------------------------------
# B1-B3: the backfill
# ---------------------------------------------------------------------------


async def test_b1_a_longer_did_keeps_its_own_nodes(open_database):
    db = await open_database()
    await _root(db, A)
    await _root(db, B)
    nodes = {
        f"message:{B}:7": ("message", _ABSENT),
        f"action:{B}:{HEX}": ("action_item", _ABSENT),
        f"graduation:{B}:{DIGITS}": ("lifecycle_event", _ABSENT),
        f"concept:{B}:foo": ("concept", B),
    }
    for node_id, (node_type, tag) in nodes.items():
        await _node(db, node_id, node_type, tag)

    await _rerun_backfill(db)

    for node_id in nodes:
        assert await _owners_of(db, node_id) == {B}, node_id


async def test_b2_a_strategy_decision_is_owned_through_its_tag_only(open_database):
    db = await open_database()
    await _root(db, A)
    tagged = f"decision:{A}:strategy:{HEX}"
    untagged = f"decision:{A}:strategy:fedcba9876543210"
    await _node(db, tagged, "strategy_decision", A)
    await _node(db, untagged, "strategy_decision")

    await _rerun_backfill(db)

    assert await _owners_of(db, tagged) == {A}
    assert await _owners_of(db, untagged) == set()


@pytest.mark.parametrize(
    "roots, tag, expected",
    [
        ((A, B), _ABSENT, set()),
        ((A, B), B, {B}),
        ((B,), _ABSENT, {B}),
    ],
    ids=["both-roots-untagged", "both-roots-tagged", "only-the-longer-root"],
)
async def test_b3_a_concept_under_a_nested_root_is_not_guessed(
    open_database, roots, tag, expected
):
    db = await open_database()
    for root in roots:
        await _root(db, root)
    node_id = f"concept:{B}:foo"
    await _node(db, node_id, "concept", tag)

    await _rerun_backfill(db)

    assert await _owners_of(db, node_id) == expected


# ---------------------------------------------------------------------------
# R1: the repair, and what agent-bound reads see after it
# ---------------------------------------------------------------------------


async def _seed_old_loop_output(db):
    """Both roots, A's own nodes, and B's nodes owned by A and B as the old loop left them."""
    await _root(db, A)
    await _root(db, B)
    await _own(db, A, A)
    await _own(db, B, B)
    b_nodes = {
        f"message:{B}:7": ("message", _ABSENT, "D2", "message:"),
        f"action:{B}:{HEX}": ("action_item", B, "D1", B),
        f"graduation:{B}:{DIGITS}": ("lifecycle_event", _ABSENT, "D2", "graduation:"),
        f"concept:{B}:foo": ("concept", B, "D1", B),
        f"concept:{B}:bar": ("concept", _ABSENT, "D3", B),
    }
    for node_id, (node_type, tag, _rule, _by) in b_nodes.items():
        await _node(db, node_id, node_type, tag)
        await _own(db, node_id, A, B)
    a_nodes = {f"message:{A}:1": "message", f"concept:{A}:x": "concept"}
    for node_id, node_type in a_nodes.items():
        await _node(db, node_id, node_type, A)
        await _own(db, node_id, A)
    return b_nodes, a_nodes


async def test_r1_the_repair_removes_a_shorter_did_from_a_longer_dids_nodes(
    open_store,
):
    a_wrapper, a_raw = await open_store(A)
    b_wrapper, b_raw = await open_store(B)
    db = a_raw.db
    b_nodes, a_nodes = await _seed_old_loop_output(db)

    counts = await _repair(db)

    assert await _marker(db)
    for node_id in b_nodes:
        assert await _owners_of(db, node_id) == {B}, node_id
    for node_id in a_nodes:
        assert await _owners_of(db, node_id) == {A}, node_id
    assert await _ledger(db) == {
        _removed_node(rule, node_id, A, by)
        for node_id, (_t, _tag, rule, by) in b_nodes.items()
    }
    assert counts["D1"] == 2 and counts["D2"] == 2 and counts["D3"] == 1
    assert counts["U"] == 0

    for node_id, (node_type, *_rest) in b_nodes.items():
        assert await a_raw.graph.get_node(node_id) is None, node_id
        assert await a_wrapper.get_node(node_id) is None, node_id
        assert await b_raw.graph.get_node(node_id) is not None, node_id
        assert await b_wrapper.get_node(node_id) is not None, node_id
        a_typed = {n.node_id for n in await a_raw.graph.get_nodes_by_type(node_type)}
        b_typed = {n.node_id for n in await b_raw.graph.get_nodes_by_type(node_type)}
        assert node_id not in a_typed and node_id in b_typed, node_id
    for node_id in a_nodes:
        assert await a_raw.graph.get_node(node_id) is not None, node_id


# ---------------------------------------------------------------------------
# R2, R3: a single-owner database loses nothing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("owner", [A, PKH], ids=["did-test", "did-pkh"])
async def test_r2_a_single_owner_database_keeps_every_row(open_store, owner):
    _wrapper, raw = await open_store(owner)
    db = raw.db
    await _own(db, owner, owner)
    nodes = {
        f"decision:{owner}:strategy:{HEX}": ("strategy_decision", owner),
        f"concept:{owner}:x:y": ("concept", owner),
        f"message:{owner}:7": ("message", _ABSENT),
        f"action:{owner}:{HEX}": ("action_item", _ABSENT),
        f"graduation:{owner}:{DIGITS}": ("lifecycle_event", _ABSENT),
    }
    for node_id, (node_type, tag) in nodes.items():
        await _node(db, node_id, node_type, tag)
        await _own(db, node_id, owner)
    before = await _node_owners(db)

    counts = await _repair(db)

    assert counts == {
        "K1": 2, "K2": 0, "D1": 0, "D2": 0, "D3": 0, "E1": 0, "E2": 0, "U": 0,
    }
    assert await _ledger(db) == set()
    assert await _node_owners(db) == before
    for node_id in nodes:
        assert await raw.graph.get_node(node_id) is not None, node_id


async def test_r3_unprovable_rows_are_kept_and_counted(open_database):
    db = await open_database()
    await _root(db, A)
    await _own(db, A, A)
    nodes = (f"concept:{A}:u:v", f"decision:{A}:strategy:{HEX}")
    for node_id in nodes:
        await _node(db, node_id)
        await _own(db, node_id, A)

    counts = await _repair(db)

    assert counts["K2"] == 2 and counts["K1"] == 0
    assert all(counts[rule] == 0 for rule in ("D1", "D2", "D3", "E1", "E2", "U"))
    for node_id in nodes:
        assert await _owners_of(db, node_id) == {A}


async def test_d3_needs_the_node_to_sit_under_the_longer_root(open_database):
    """D3 ties only a node whose id begins with the longer root's head.

    With both A and B as roots, A's untagged ``concept:{A}:u:v`` does not
    begin ``concept:{B}:``, so B cannot be its owner. It is a K2 row and A
    keeps it. A D3 that only asked whether some longer root exists would
    delete A's own concept.
    """
    db = await open_database()
    for root in (A, B):
        await _root(db, root)
        await _own(db, root, root)
    mine = f"concept:{A}:u:v"
    await _node(db, mine)
    await _own(db, mine, A)

    counts = await _repair(db)

    assert counts["D3"] == 0 and counts["K2"] == 1
    assert await _owners_of(db, mine) == {A}
    assert await _ledger(db) == set()


async def test_d3_is_decided_by_the_longest_qualifying_root(open_database):
    """Several longer roots qualify: ``decided_by`` names the longest (rv-4257-2, C1)."""
    db = await open_database()
    c = f"{B}:c"
    for root in (A, B, c):
        await _root(db, root)
        await _own(db, root, root)
    tied = f"concept:{c}:foo"
    await _node(db, tied)
    await _own(db, tied, A)

    counts = await _repair(db)

    assert counts["D3"] == 1
    assert await _owners_of(db, tied) == set()
    assert _removed_node("D3", tied, A, c) in await _ledger(db)


async def test_f1_an_unknown_transaction_state_refuses(open_database, monkeypatch):
    """F1 fails closed: ``owns_open_transaction`` of ``None`` refuses, as ``True`` does."""
    db = await open_database()
    b_nodes, _a_nodes = await _seed_old_loop_output(db)
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )
    before = await _node_owners(db)
    monkeypatch.setattr(
        type(db), "owns_open_transaction", property(lambda self: None)
    )

    with pytest.raises(OwnershipRepairError, match="refused"):
        await db._repair_ownership_4257()

    assert await _node_owners(db) == before
    assert not await _marker(db)


async def test_a_candidate_is_judged_by_its_remainder_alone(open_database):
    """An owner row whose remainder is clean is no candidate, whatever its owner."""
    db = await open_database()
    clean, empty = "message::7", "message::"
    for node_id in (clean, empty):
        await _node(db, node_id, "message")
        await _own(db, node_id, "")

    counts = await _repair(db)

    assert await _owners_of(db, clean) == {""}
    # An empty remainder is a candidate, counted, but not D2: it names only
    # its owner (rv-4257-4). It is kept under K2.
    assert await _owners_of(db, empty) == {""}
    assert counts["D2"] == 0 and counts["K2"] == 1
    assert await _ledger(db) == set()


_TOKEN_NODE_TYPES = {
    "message:": "message",
    "action:": "action_item",
    "graduation:": "lifecycle_event",
}


@pytest.mark.parametrize("prefix", list(_TOKEN_NODE_TYPES))
async def test_r9_an_empty_suffix_row_and_its_edges_are_kept(open_store, prefix):
    """R9 (rv-4257-4): ``{P}{X}:`` with no tag names only X, so nothing changes.

    The fleet holds one such ``message:{X}:`` node per agent, with thousands
    of edges. Deleting X's row under D2 would let E1 strip X's edge-owner rows
    and leave those edges unreadable to X.
    """
    _wrapper, raw = await open_store(A)
    db = raw.db
    await _own(db, A, A)
    empty = f"{prefix}{A}:"
    await _node(db, empty, _TOKEN_NODE_TYPES[prefix])
    await _own(db, empty, A)
    targets = [f"concept:{A}:x", f"concept:{A}:y"]
    for target in targets:
        await _node(db, target, "concept", A)
        await _own(db, target, A)
        await _edge(db, empty, target, owners=(A,))
    nodes_before, edges_before = await _node_owners(db), await _edge_owners(db)

    counts = await _repair(db)

    assert counts["K2"] == 1
    assert all(counts[rule] == 0 for rule in ("D1", "D2", "D3", "E1", "E2", "U"))
    assert await _ledger(db) == set()
    assert await _node_owners(db) == nodes_before
    assert await _edge_owners(db) == edges_before
    readable = await raw.graph.get_edges(empty, direction="out")
    assert {edge.target_id for edge in readable} == set(targets)


async def test_an_empty_suffix_under_a_nested_root_stays_with_its_own_agent(open_database):
    """ar-4291-1 P3-4: the one case where "names only X" decides between two agents.

    With roots A and B (B's DID extends A's), ``message:{B}:`` is B's id with an
    empty suffix, and also, as a string, A's id with suffix ``b:``. A token
    suffix never holds ``:``, so A's reading is the false one: A's row goes
    under D2, and B's row (empty remainder) stays under K2.
    """
    db = await open_database()
    for root in (A, B):
        await _root(db, root)
        await _own(db, root, root)
    node = f"message:{B}:"
    await _node(db, node, "message")
    await _own(db, node, A, B)

    counts = await _repair(db)

    assert counts["D2"] == 1 and counts["K2"] == 1
    assert await _owners_of(db, node) == {B}
    assert await _ledger(db) == {_removed_node("D2", node, A, "message:")}


async def test_r10_an_empty_suffix_row_tagged_to_another_agent_is_removed(open_database):
    """R10 (rv-4257-4): the tag still decides. Tagged to Y, X's row goes under D1."""
    db = await open_database()
    other = "did:test:z"
    await _root(db, A)
    await _own(db, A, A)
    empty = f"message:{A}:"
    await _node(db, empty, "message", other)
    await _own(db, empty, A)

    counts = await _repair(db)

    assert counts["D1"] == 1 and counts["D2"] == 0
    assert await _owners_of(db, empty) == set()
    assert await _ledger(db) == {_removed_node("D1", empty, A, other)}


# ---------------------------------------------------------------------------
# R4: edges
# ---------------------------------------------------------------------------


async def test_r4_edges_follow_only_proven_removals(open_database):
    db = await open_database()
    await _root(db, A)
    await _root(db, B)
    await _own(db, A, A)
    await _own(db, B, B)
    # B's message nodes, wrongly owned by A as well: D2.
    m1, m2, m3 = (f"message:{B}:{n}" for n in (1, 2, 3))
    for node_id in (m1, m2, m3):
        await _node(db, node_id, "message")
        await _own(db, node_id, A, B)
    # A's own nodes.
    a1, a2 = f"message:{A}:1", f"message:{A}:2"
    for node_id in (a1, a2):
        await _node(db, node_id, "message", A)
        await _own(db, node_id, A)
    # B's untagged concepts, owned by A and B: D3.
    c1, c2 = f"concept:{B}:p", f"concept:{B}:q"
    for node_id in (c1, c2):
        await _node(db, node_id)
        await _own(db, node_id, A, B)

    await _edge(db, m1, m2)  # (a) ownerless between B's nodes
    await _edge(db, m3, a1, "follows", owners=(A,))  # (b) A's row at a removed node
    await _edge(db, a1, a2)  # (c) unrelated, ownerless, A's nodes
    await _edge(db, c1, c2)  # (d) ownerless between two D3 nodes
    await _edge(db, m1, c1, "relates")  # (d) one D2 endpoint, one D3 endpoint
    await _edge(db, m2, m3, "follows", owners=(A,))  # E1 leaves it ownerless
    before_edges = await _edge_owners(db)

    counts = await _repair(db)

    edges = await _edge_owners(db)
    assert (m1, m2, "mentions", B) in edges  # (a)
    assert (m3, a1, "follows", A) not in edges  # (b)
    assert not any(row[:2] == (a1, a2) for row in edges)  # (c)
    assert not any(row[:2] == (c1, c2) for row in edges)  # (d)
    assert not any(row[:2] == (m1, c1) for row in edges)  # (d)
    # An edge whose only owner E1 removed is not handed to another agent.
    assert not any(row[:2] == (m2, m3) for row in edges)
    ledger = await _ledger(db)
    assert _edge_row("added", "E2", m1, m2, "mentions", B, m1) in ledger
    assert _edge_row("removed", "E1", m3, a1, "follows", A, m3) in ledger
    assert _edge_row("removed", "E1", m2, m3, "follows", A, m2) in ledger
    assert counts["E1"] == 2 and counts["E2"] == 1
    assert edges == (before_edges - {
        (m3, a1, "follows", A), (m2, m3, "follows", A),
    }) | {(m1, m2, "mentions", B)}


# ---------------------------------------------------------------------------
# R5: once, and a rival that finished first
# ---------------------------------------------------------------------------


async def test_r5_the_repair_runs_once(open_database, monkeypatch):
    db = await open_database()
    assert await _marker(db), "the first boot records the marker"
    b_nodes, _a_nodes = await _seed_old_loop_output(db)
    await _repair(db)
    owners, ledger = await _node_owners(db), await _ledger(db)

    applied = []
    real_apply = db._apply_ownership_4257_repair

    async def spy():
        applied.append(True)
        return await real_apply()

    monkeypatch.setattr(db, "_apply_ownership_4257_repair", spy)
    await db._init_schema()
    assert applied == [], "a second boot ran the repair again"
    assert await db._repair_ownership_4257() is None
    assert applied == []
    assert (await _node_owners(db), await _ledger(db)) == (owners, ledger)


async def test_r5_a_rival_that_finishes_while_this_call_waits_leaves_it_nothing(
    open_database, monkeypatch
):
    db = await open_database()
    rival = await open_database()
    await _seed_old_loop_output(db)
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )

    applied = []
    real_apply = db._apply_ownership_4257_repair

    async def spy():
        applied.append(True)
        return await real_apply()

    real_lock = db.migration_lock

    @asynccontextmanager
    async def lock_after_rival(name):
        # The rival completes the repair between this call's decision to
        # repair and its acquisition of the lock.
        assert await rival._repair_ownership_4257() is not None
        async with real_lock(name):
            yield

    monkeypatch.setattr(db, "_apply_ownership_4257_repair", spy)
    monkeypatch.setattr(db, "migration_lock", lock_after_rival)
    owners_after_rival = None

    assert await db._repair_ownership_4257() is None
    owners_after_rival = await _node_owners(rival)
    assert applied == []
    assert await _node_owners(db) == owners_after_rival
    runs = await db.fetchall(
        "SELECT DISTINCT recorded_at FROM ownership_repair_ledger"
    )
    assert len(runs) == 1


# ---------------------------------------------------------------------------
# R6: failure
# ---------------------------------------------------------------------------


def _repair_errors(caplog):
    return [
        record for record in caplog.records
        if record.levelno >= logging.ERROR and OWNERSHIP_4257_REPAIR in record.getMessage()
    ]


async def test_r6a_a_failed_repair_rolls_back_logs_once_and_is_not_retried(
    open_database, monkeypatch, caplog
):
    db = await open_database()
    b_nodes, _a_nodes = await _seed_old_loop_output(db)
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )
    owners, edges, ledger = (
        await _node_owners(db), await _edge_owners(db), await _ledger(db),
    )
    real_apply = db._apply_ownership_4257_repair

    async def apply_then_fail():
        await real_apply()
        raise QueryError("injected database failure after the repair's writes")

    monkeypatch.setattr(db, "_apply_ownership_4257_repair", apply_then_fail)
    caplog.set_level(logging.INFO, logger=async_database.logger.name)

    await db._init_schema()

    assert not await _marker(db)
    assert await _node_owners(db) == owners
    assert await _edge_owners(db) == edges
    assert await _ledger(db) == ledger
    (error_line,) = _repair_errors(caplog)
    # The ERROR line carries the full text, and begins as doctor says (#4293).
    assert error_line.getMessage().startswith(OWNERSHIP_4257_PENDING_LOG)
    assert "injected database failure" in error_line.getMessage()
    state = await db.ownership_repair_state()
    assert state.pending and state.attempted
    assert state.reason == "failed: QueryError"

    attempts = []
    real_repair = db._repair_ownership_4257

    async def counted():
        attempts.append(True)
        return await real_repair()

    monkeypatch.setattr(db, "_repair_ownership_4257", counted)
    await db._init_schema()
    assert attempts == [], "a second _init_schema in this process attempted it"

    async_database._OWNERSHIP_REPAIR_ATTEMPTS.clear()
    monkeypatch.setattr(db, "_apply_ownership_4257_repair", real_apply)
    await db._init_schema()
    assert attempts == [True]
    assert await _marker(db)
    for node_id in b_nodes:
        assert await _owners_of(db, node_id) == {B}
    assert not (await db.ownership_repair_state()).pending


async def test_r6b_a_defect_in_the_repair_fails_loudly(open_database, monkeypatch):
    db = await open_database()
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )

    async def defect():
        raise TypeError("a defect in the repair")

    monkeypatch.setattr(db, "_apply_ownership_4257_repair", defect)
    with pytest.raises(TypeError, match="a defect in the repair"):
        await db._init_schema()
    assert not await _marker(db)
    assert async_database._OWNERSHIP_REPAIR_ATTEMPTS == {}


@pytest.mark.parametrize(
    "error",
    [
        ExecutionCommitOutcomeError("unknown"),
        ExecutionAuthorityError("execution authority was lost"),
    ],
    ids=["commit-outcome", "execution-authority"],
)
async def test_r6c_execution_control_is_reraised_unchanged(
    open_database, monkeypatch, error
):
    db = await open_database()
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )

    async def control():
        raise error

    monkeypatch.setattr(db, "_apply_ownership_4257_repair", control)
    with pytest.raises(Exception) as raised:
        await db._init_schema()
    # The repair's boundary re-raises what its transaction raised, unchanged:
    # the error itself, or (PostgreSQL) the owner's wrapper carrying it.
    assert raised.value is error or raised.value.__cause__ is error
    assert is_execution_control_error(raised.value)
    assert not isinstance(raised.value, OwnershipRepairError)
    assert not await _marker(db)


async def test_r6d_the_repair_refuses_inside_an_open_transaction(
    open_database, monkeypatch
):
    """F1 pin. The refusal does not depend on the backend, so both run it.

    SQLite is the case that motivates it: a same-task ``transaction()`` joins
    the caller's, so a repair that failed part-way would commit its partial
    work with the caller. PostgreSQL would nest a savepoint instead, but F1
    refuses there too rather than rest the repair on that difference.
    """
    db = await open_database()
    b_nodes, _a_nodes = await _seed_old_loop_output(db)
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )
    victim = f"message:{B}:7"
    owners = await _node_owners(db)
    assert (victim, A) in owners

    async def delete_then_fail():
        # Were the repair to run here, inside the caller's transaction, this
        # partial delete would commit with it on SQLite.
        await db.execute(
            "DELETE FROM graph_node_owners WHERE node_id = ? AND agent_id = ?",
            (victim, A),
        )
        raise QueryError("injected failure after the first delete")

    monkeypatch.setattr(db, "_apply_ownership_4257_repair", delete_then_fail)
    async with db.transaction():
        await db._attempt_ownership_4257_repair()

    assert await _node_owners(db) == owners
    assert not await _marker(db)
    state = await db.ownership_repair_state()
    assert state.pending and state.attempted
    assert "refused" in state.reason


async def test_r6e_health_reports_a_pending_repair_and_its_reason(
    open_database, monkeypatch
):
    db = await open_database()
    clean = await check_ownership_repair(db)
    assert clean["status"] == "pass", clean

    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )
    never_attempted = await check_ownership_repair(db)
    assert never_attempted["status"] == "warn"
    assert "has not attempted it" in never_attempted["message"]

    async def fail():
        raise QueryError("injected for health")

    monkeypatch.setattr(db, "_apply_ownership_4257_repair", fail)
    await db._attempt_ownership_4257_repair()
    failed = await check_ownership_repair(db)
    assert failed["status"] == "warn"
    assert OWNERSHIP_4257_REPAIR in failed["message"]
    assert "its last attempt in this process failed: QueryError" in failed["message"]
    assert failed["details"]["reason"] == "failed: QueryError"
    # The driver's text stays in the ERROR log (#4293).
    assert "injected for health" not in json.dumps(failed)


async def test_r6e_doctor_reports_a_pending_repair_without_a_reason(tmp_path):
    """Amended by #4293: doctor names the ERROR line, not health checks.

    rv-4257-3 had doctor report the reason; only the attempting process holds
    it, and doctor usually runs while the host, and so health, is down.
    """
    from kestrel_sovereign import doctor

    assert doctor._OWNERSHIP_REPAIR == OWNERSHIP_4257_REPAIR
    assert doctor._OWNERSHIP_REPAIR_PENDING_LOG == OWNERSHIP_4257_PENDING_LOG
    path = tmp_path / "kestrel_prime.db"
    db = await AsyncDatabase.sqlite(str(path))
    try:
        await _root(db, A)
        await _own(db, A, A)
    finally:
        await db.close()

    def report_for():
        source = doctor._resolve_governance_source(path, {}, tmp_path)
        assert isinstance(source, doctor._GovernanceSource)
        reading = doctor._AgentGovernance(
            name="a", agent_dir=tmp_path, source=source, node=None
        )
        report = doctor.DoctorReport()
        doctor._check_ownership_repair([reading, reading], report)
        return report

    assert report_for().warn == []

    import sqlite3
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
        )
    # Even a reason this process holds is not doctor's to report.
    async_database._OWNERSHIP_REPAIR_ATTEMPTS[sqlite_ownership_repair_key(str(path))] = (
        async_database._OwnershipRepairAttempt(reason="was refused: in-process only")
    )
    report = report_for()
    assert report.ready
    (warning,) = report.warn
    assert OWNERSHIP_4257_REPAIR in warning and "has not completed" in warning
    assert "in-process only" not in warning
    assert f"ERROR line beginning '{OWNERSHIP_4257_PENDING_LOG}'" in warning
    assert "health" not in warning


async def test_r6f_two_spellings_of_one_sqlite_file_share_one_guard(
    tmp_path, monkeypatch
):
    path = tmp_path / "shared.db"
    link = tmp_path / "link.db"
    first = await AsyncDatabase.sqlite(str(path))
    os.symlink(path, link)
    monkeypatch.chdir(tmp_path)
    second = await AsyncDatabase.sqlite("link.db")
    try:
        assert sqlite_ownership_repair_key(str(path)) == sqlite_ownership_repair_key(
            "link.db"
        )
        key = await first._ownership_repair_key()
        assert key == await second._ownership_repair_key()

        await first.execute(
            "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
        )

        async def fail():
            raise QueryError("injected for the guard")

        monkeypatch.setattr(first, "_apply_ownership_4257_repair", fail)
        await first._attempt_ownership_4257_repair()
        attempts = []

        async def counted():
            attempts.append(True)

        monkeypatch.setattr(second, "_repair_ownership_4257", counted)
        await second._attempt_ownership_4257_repair()
        assert attempts == [], "the other spelling attempted the repair again"
        state = await second.ownership_repair_state()
        assert state.attempted and state.reason == "failed: QueryError"
    finally:
        await second.close()
        await first.close()


async def test_r6f_in_memory_databases_never_share_a_guard():
    first = await AsyncDatabase.sqlite(":memory:")
    second = await AsyncDatabase.sqlite(":memory:")
    try:
        assert await first._ownership_repair_key() != await second._ownership_repair_key()
    finally:
        await second.close()
        await first.close()


async def test_r6f_the_postgres_key_carries_no_credentials(open_database):
    db = await open_database()
    if db.backend_type != "postgres":
        pytest.skip("PostgreSQL key")
    other = await open_database()
    key = await db._ownership_repair_key()
    assert key == await other._ownership_repair_key()
    assert key[0] == "postgres" and len(key) == 5
    assert all(part is not None for part in key[2:]), key
    assert key[2], "the server's port setting is part of the key"
    url = os.environ["TEST_POSTGRES_URL"]
    from urllib.parse import urlsplit
    password = urlsplit(url).password
    assert not password or all(password not in str(part) for part in key)
    assert url not in str(key)


# ---------------------------------------------------------------------------
# R7: the ledger restores both owner tables
# ---------------------------------------------------------------------------


async def test_r7_reversing_the_ledger_restores_both_owner_tables(open_database):
    db = await open_database()
    await _seed_old_loop_output(db)
    m1, m2 = f"message:{B}:1", f"message:{B}:2"
    for node_id in (m1, m2):
        await _node(db, node_id, "message")
        await _own(db, node_id, A, B)
    await _edge(db, m1, m2)
    await _edge(db, f"message:{B}:7", A, "follows", owners=(A,))
    before = (await _node_owners(db), await _edge_owners(db))

    counts = await _repair(db)
    assert counts["E1"] >= 1 and counts["E2"] >= 1
    assert (await _node_owners(db), await _edge_owners(db)) != before

    await db.execute(
        "DELETE FROM graph_edge_owners WHERE EXISTS ("
        "  SELECT 1 FROM ownership_repair_ledger l "
        "  WHERE l.action = 'added' AND l.kind = 'edge' "
        "    AND l.source_id = graph_edge_owners.source_id "
        "    AND l.target_id = graph_edge_owners.target_id "
        "    AND l.label = graph_edge_owners.label "
        "    AND l.agent_id = graph_edge_owners.agent_id)"
    )
    await db.execute(
        "INSERT INTO graph_edge_owners (source_id, target_id, label, agent_id) "
        "SELECT source_id, target_id, label, agent_id FROM ownership_repair_ledger "
        "WHERE action = 'removed' AND kind = 'edge'"
    )
    await db.execute(
        "INSERT INTO graph_node_owners (node_id, agent_id) "
        "SELECT node_id, agent_id FROM ownership_repair_ledger "
        "WHERE action = 'removed' AND kind = 'node'"
    )
    assert (await _node_owners(db), await _edge_owners(db)) == before


async def test_the_ledger_rejects_a_row_whose_kind_does_not_match_its_columns(
    open_database,
):
    db = await open_database()
    with pytest.raises(Exception) as raised:
        await db.execute(
            "INSERT INTO ownership_repair_ledger (repair, action, kind, rule, "
            "node_id, source_id, agent_id, decided_by, recorded_at) "
            "VALUES ('r', 'removed', 'node', 'D1', 'n', 's', 'a', 'b', 't')"
        )
    assert "check" in str(raised.value).lower()


# ---------------------------------------------------------------------------
# R8: the ledger is operator-only
# ---------------------------------------------------------------------------


def test_r8_only_the_repair_names_the_ledger():
    """No store method, tool or agent-bound row reader names the ledger.

    Whole-file backups (``create_backup_blob`` and the sovereignty export
    built on it) copy the SQLite file and so include the ledger like every
    other table (rv-4257-5); they read no table by name, so this test does
    not see them.
    """
    import kestrel_sovereign

    package = os.path.dirname(kestrel_sovereign.__file__)
    naming = []
    for directory, _dirs, files in os.walk(package):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(directory, name)
            with open(path, encoding="utf-8") as handle:
                if "ownership_repair_ledger" in handle.read():
                    naming.append(os.path.relpath(path, package))
    assert naming == [os.path.join("storage", "async_database.py")]


async def test_r8_the_database_explorer_returns_no_ledger_row():
    from fastapi import HTTPException

    from kestrel_sovereign.endpoints import database

    assert "ownership_repair_ledger" not in database.ALLOWED_TABLES
    with pytest.raises(HTTPException) as refused:
        await database.query_database_table(None, "ownership_repair_ledger")
    assert refused.value.status_code == 403


async def test_r8_agent_bound_reads_return_no_ledger_row(open_store):
    wrapper, raw = await open_store(A)
    db = raw.db
    await _seed_old_loop_output(db)
    await _repair(db)
    assert await _ledger(db), "the ledger holds rows to look for"
    for node_id in (
        "ownership_repair_ledger", OWNERSHIP_4257_REPAIR, f"message:{B}:7",
    ):
        assert await raw.graph.get_node(node_id) is None
        assert await wrapper.get_node(node_id) is None


def test_the_repair_error_is_not_a_database_error():
    from kestrel_sovereign.storage.db import DatabaseError

    assert not issubclass(OwnershipRepairError, DatabaseError)


async def test_health_runs_the_ownership_repair_check(open_database):
    from types import SimpleNamespace

    from kestrel_sovereign.features.health.checks import run_standard_checks

    db = await open_database()
    agent = SimpleNamespace(
        bootstrap_service=None, context_manager=None, dispatcher=None,
        llm_service=None, memory_retriever=None, memory_consolidator=None,
        storage=None,
    )
    checks = {check["name"]: check for check in await run_standard_checks(agent, db)}
    assert checks["ownership_repair"]["status"] == "pass"


def test_doctor_runs_the_ownership_repair_check(tmp_path, monkeypatch):
    from kestrel_sovereign import doctor

    calls = []
    monkeypatch.setattr(
        doctor, "_check_ownership_repair",
        lambda readings, report: calls.append(list(readings)),
    )
    monkeypatch.setattr(doctor, "_check_core_lock", lambda report: None)
    monkeypatch.setattr(doctor, "_check_semantic_registry", lambda report: None)
    doctor.diagnose(tmp_path)
    assert calls == [[]]


# ---------------------------------------------------------------------------
# #4293: how a pending or failed repair is reported (F3)
# ---------------------------------------------------------------------------


#: A node id as PostgreSQL quotes it in a constraint error's DETAIL line. A
#: ``concept:`` id holds label text, so it must not reach health.
_SECRET_NODE = f"concept:{B}:a private label"


def _postgres_unique_violation():
    """A real asyncpg UniqueViolationError whose text carries a DETAIL line."""
    import asyncpg

    return asyncpg.UniqueViolationError.new({
        "C": "23505",
        "M": 'duplicate key value violates unique constraint "graph_node_owners_pkey"',
        "D": f"Key (node_id, agent_id)=({_SECRET_NODE}, {A}) already exists.",
    })


async def _health_log_text(db, monkeypatch):
    """Run the health feature once on ``db``; return what ``health_log`` kept."""
    from types import SimpleNamespace

    from kestrel_sovereign.features.health.feature import HealthFeature

    monkeypatch.setattr(HealthFeature, "_start_background_loop", lambda self: None)
    agent = SimpleNamespace(
        did=A, agent_id=A, _raw_storage=SimpleNamespace(db=db), storage=None,
        bootstrap_service=None, context_manager=None, dispatcher=None,
        llm_service=None, memory_retriever=None, memory_consolidator=None,
    )
    feature = HealthFeature(agent)
    await feature.initialize()
    result = await feature._run_health()
    rows = await db.fetchall(
        "SELECT checks_json FROM health_log WHERE id = ?", (result["id"],)
    )
    assert len(rows) == 1, "the health run was not kept in health_log"
    (ownership,) = [c for c in result["checks"] if c["name"] == "ownership_repair"]
    return rows[0][0], ownership


async def test_4293_health_names_a_postgres_error_by_class_and_sqlstate_only(
    open_database, monkeypatch, caplog
):
    """P2-2: the DETAIL line's key values stay in the ERROR log."""
    db = await open_database()
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )
    driver = _postgres_unique_violation()

    async def fail():
        raise QueryError(f"Query failed: {driver}\nQuery: INSERT ...") from driver

    monkeypatch.setattr(db, "_apply_ownership_4257_repair", fail)
    caplog.set_level(logging.INFO, logger=async_database.logger.name)
    await db._init_schema()

    (error_line,) = _repair_errors(caplog)
    assert _SECRET_NODE in error_line.getMessage(), "the ERROR log keeps the text"

    check = await check_ownership_repair(db)
    reason = "failed: QueryError from UniqueViolationError (SQLSTATE 23505)"
    assert check["details"]["reason"] == reason
    assert reason in check["message"]
    kept, ownership = await _health_log_text(db, monkeypatch)
    assert ownership["details"]["reason"] == reason
    for surface in (json.dumps(check), kept):
        for fragment in (_SECRET_NODE, "a private label", "already exists",
                         "duplicate key", "DETAIL"):
            assert fragment not in surface, (fragment, surface)


async def test_4293_a_real_constraint_error_reaches_health_without_its_key(
    open_database, monkeypatch, caplog
):
    """P2-2 on the database itself: PostgreSQL quotes the key; health must not."""
    db = await open_database()
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )

    async def duplicate():
        for _ in range(2):
            await db.execute(
                "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
                (_SECRET_NODE, A),
            )

    monkeypatch.setattr(db, "_apply_ownership_4257_repair", duplicate)
    caplog.set_level(logging.INFO, logger=async_database.logger.name)
    await db._attempt_ownership_4257_repair()

    assert await _owners_of(db, _SECRET_NODE) == set(), "the repair rolled back"
    (error_line,) = _repair_errors(caplog)
    check = await check_ownership_repair(db)
    reason = check["details"]["reason"]
    if db.backend_type == "postgres":
        assert _SECRET_NODE in error_line.getMessage()
        assert "UniqueViolationError" in reason and "(SQLSTATE 23505)" in reason
    else:
        assert "UNIQUE constraint failed" in error_line.getMessage()
        assert "IntegrityError" in reason and "SQLSTATE" not in reason
    kept, _ownership = await _health_log_text(db, monkeypatch)
    for surface in (json.dumps(check), kept):
        assert _SECRET_NODE not in surface and "a private label" not in surface
        assert "constraint" not in surface


async def test_4293_a_state_read_failure_reaches_health_without_its_text(
    open_database, monkeypatch
):
    db = await open_database()
    driver = _postgres_unique_violation()

    async def unreadable():
        raise QueryError(f"Query failed: {driver}") from driver

    monkeypatch.setattr(db, "ownership_repair_state", unreadable)
    check = await check_ownership_repair(db)
    assert check["status"] == "warn"
    assert check["message"] == (
        "Ownership repair state could not be read: "
        "QueryError from UniqueViolationError (SQLSTATE 23505)"
    )
    assert _SECRET_NODE not in json.dumps(check)


def test_4293_the_summary_carries_no_text_and_a_well_formed_sqlstate_only():
    from kestrel_sovereign.storage.async_database import database_error_summary

    driver = _postgres_unique_violation()
    wrapped = QueryError(f"Query failed: {driver}")
    wrapped.__cause__ = driver
    assert database_error_summary(wrapped) == (
        "QueryError from UniqueViolationError (SQLSTATE 23505)"
    )

    class Odd(Exception):
        sqlstate = "not a code: Key (x)=(secret)"

    assert database_error_summary(Odd("secret text")) == "Odd"
    loop = QueryError("a")
    loop.__cause__ = loop
    assert database_error_summary(loop) == "QueryError"


class _UnknownAdapter:
    """A backend adapter that is neither SQLite nor PostgreSQL (F1's ``None``).

    It delegates every call to a real backend but cannot say whether a
    transaction is open, and has no file to key the guard by.
    """

    backend_type = "custom"

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        if name in ("owns_open_transaction", "db_path"):
            raise AttributeError(name)
        return getattr(self._inner, name)


async def test_4293_an_adapter_refused_on_every_start_fails_health(open_database):
    """P3-3(a): F1 refuses it every time, so health must not read ``pass``."""
    db = await open_database()
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )
    custom = AsyncDatabase(_UnknownAdapter(db.backend))
    assert custom.owns_open_transaction is None

    before = await check_ownership_repair(custom)
    assert before["status"] == "fail", before
    assert before["details"]["refused_on_every_start"] is True
    assert before["details"]["attempted"] is False
    assert "cannot say whether a transaction is open" in before["message"]

    await custom._attempt_ownership_4257_repair()
    assert not await _marker(custom)
    after = await check_ownership_repair(custom)
    assert after["status"] == "fail", after
    assert after["details"]["attempted"] is True
    assert after["details"]["reason"].startswith("was refused")
    assert "no start can run it here" in after["message"]

    # A known adapter with the same pending marker is only a warning.
    assert (await check_ownership_repair(db))["status"] == "warn"


async def test_4293_an_unidentified_database_is_recorded_and_logged_once(
    open_database, monkeypatch, caplog
):
    """P3-3(b): health names why, and boot does not log the ERROR again."""
    db = await open_database()
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )
    driver = _postgres_unique_violation()

    async def unidentifiable():
        raise QueryError(f"Query failed: {driver}") from driver

    monkeypatch.setattr(db, "_ownership_repair_key", unidentifiable)
    caplog.set_level(logging.INFO, logger=async_database.logger.name)
    await db._init_schema()
    await db._init_schema()

    (error_line,) = _repair_errors(caplog)
    assert error_line.getMessage().startswith(OWNERSHIP_4257_PENDING_LOG)
    reason = (
        "could not identify this database for it: "
        "QueryError from UniqueViolationError (SQLSTATE 23505)"
    )
    for check in [await check_ownership_repair(db)]:
        assert check["status"] == "warn"
        assert check["details"] == {
            "marker": OWNERSHIP_4257_REPAIR, "attempted": True,
            "reason": reason, "refused_on_every_start": False,
        }
        assert "has not attempted" not in check["message"]
        assert _SECRET_NODE not in json.dumps(check)

    # Another database object this process cannot identify keeps its own
    # reason but logs nothing more.
    other = await open_database()
    await other.execute(
        "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
    )
    monkeypatch.setattr(other, "_ownership_repair_key", unidentifiable)
    await other._attempt_ownership_4257_repair()
    assert len(_repair_errors(caplog)) == 1
    assert (await other.ownership_repair_state()).reason == reason

    # Identified again, the record stands until an attempt replaces it, even
    # one that execution control interrupts and so leaves no record.
    monkeypatch.delattr(db, "_ownership_repair_key")
    state = await db.ownership_repair_state()
    assert state.attempted and state.reason == reason

    async def interrupted():
        raise ExecutionCommitOutcomeError("unknown")

    monkeypatch.setattr(db, "_repair_ownership_4257", interrupted)
    with pytest.raises(ExecutionCommitOutcomeError):
        await db._attempt_ownership_4257_repair()
    state = await db.ownership_repair_state()
    assert not state.attempted and state.reason is None, state
    monkeypatch.delattr(db, "_repair_ownership_4257")
    await db._init_schema()
    assert await _marker(db)
    assert (await check_ownership_repair(db))["status"] == "pass"


async def test_4293_doctor_reports_a_pending_repair_on_the_host_features_database(
    tmp_path,
):
    """P3-2: doctor reads the host-features database read-only."""
    import sqlite3
    from contextlib import closing

    from kestrel_sovereign import doctor

    host_dir = tmp_path / "host-data"
    host_dir.mkdir(mode=0o700)
    path = host_dir / "host-features.db"
    env = {"KESTREL_HOST_DB_PATH": str(path), "HOME": str(tmp_path / "home")}

    def report_for(environment=env):
        report = doctor.DoctorReport()
        doctor._check_host_ownership_repair(
            environment, tmp_path, report, host_state_verified=True
        )
        return report

    assert report_for().warn == [], "an absent database is a first boot"
    db = await AsyncDatabase.sqlite(str(path))
    await db.close()
    assert report_for().warn == []

    with closing(sqlite3.connect(str(path))) as conn, conn:
        conn.execute(
            "DELETE FROM schema_backfills WHERE name = ?", (OWNERSHIP_4257_REPAIR,)
        )
    files = sorted(entry.name for entry in host_dir.iterdir())
    content = path.read_bytes()
    report = report_for()
    assert report.ready
    (warning,) = report.warn
    assert warning.startswith(f"host-features database {path}:")
    assert OWNERSHIP_4257_REPAIR in warning and "has not completed" in warning
    assert f"ERROR line beginning '{OWNERSHIP_4257_PENDING_LOG}'" in warning
    assert sorted(entry.name for entry in host_dir.iterdir()) == files
    assert path.read_bytes() == content, "doctor changed the host database"

    # The implicit location, under the agent-data root, is read the same way.
    data_root = tmp_path / "agent_data"
    (data_root / "host-data").mkdir(parents=True, mode=0o700)
    implicit = data_root / "host-data" / "host-features.db"
    path.rename(implicit)
    (warning,) = report_for(
        {"KESTREL_DB_PATH": str(data_root), "HOME": str(tmp_path / "home")}
    ).warn
    assert warning.startswith(f"host-features database {implicit}:")

    # With no database there yet, the start migrates the legacy store, so
    # that is the one doctor reads.
    legacy = tmp_path / "kestrel_host.db"
    implicit.rename(legacy)
    legacy_env = {"HOME": str(tmp_path / "home")}
    (warning,) = report_for(legacy_env).warn
    assert warning.startswith(f"host-features database {legacy}:")
    legacy.rename(implicit)

    # A database a read-only check cannot open without changing it is named.
    wal = implicit.with_name(implicit.name + "-wal")
    wal.write_bytes(b"")
    (warning,) = report_for(
        {"KESTREL_DB_PATH": str(data_root), "HOME": str(tmp_path / "home")}
    ).warn
    assert "could not be checked" in warning
    assert not implicit.with_name(implicit.name + "-shm").exists()


def test_4293_doctor_runs_the_host_ownership_repair_check(tmp_path, monkeypatch):
    from kestrel_sovereign import doctor

    calls = []
    monkeypatch.setattr(
        doctor, "_check_host_ownership_repair",
        lambda env, project_dir, report, *, host_state_verified: calls.append(
            project_dir
        ),
    )
    monkeypatch.setattr(doctor, "_check_core_lock", lambda report: None)
    monkeypatch.setattr(doctor, "_check_semantic_registry", lambda report: None)
    doctor.diagnose(tmp_path)
    assert calls == [tmp_path]
