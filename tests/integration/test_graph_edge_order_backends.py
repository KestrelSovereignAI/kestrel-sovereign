"""``graph_edges.recorded_at`` is derived by the database and indexed for paging (#4283).

``query_in_edges`` read each in-edge's stamp out of its JSON ``properties``, so
every page read and sorted all of the target's in-edges. The stamp is now a
column that triggers derive on every write, whichever writer it comes from,
and an index holds each target's edges in the read's order. Every case runs on
SQLite and on PostgreSQL; the PostgreSQL case is in the native-PostgreSQL
lane, where a skip is a failure.

The conditions are rv-4283-1's: C1, one derivation rule; C2, the trigger never
fails a write that succeeds without it; C3, every writer ends with the derived
value; C4, the migration adds the column and its triggers, then backfills in
batches; C5, the read is an index walk with no sort.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from kestrel_sovereign.identity.continuity_verifier import (
    AuditTrail,
    ContinuityScore,
    MigrationCertificate,
)
from kestrel_sovereign.identity.importer import IdentityImporter
from kestrel_sovereign.storage import graph_edge_order
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.async_graph_store import (
    AsyncGraphStore,
    Edge,
    EdgePagePosition,
    GraphNode,
    InEdge,
)
from kestrel_sovereign.storage.graph_edge_order import (
    EDGE_ORDER_INDEX,
    EDGE_ORDER_NAME_PREFIX,
    EDGE_ORDER_PROPERTY,
    EdgeOrderDialect,
    edge_order_backfill_marker,
    edge_order_mechanism,
    edge_order_stamp_from_column,
    edge_order_stamp_select,
)
from tests.utils.postgres_schema import (
    disposable_postgres_schema,
    pgvector_schema,
    postgres_test_url,
    with_search_path,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

AGENT = "did:test:edge-order"
TARGET = f"concept:{AGENT}:alice"
LABEL = "mentions"

#: ``graph_edges`` as every release before #4283 created it.
PRE_4283_GRAPH_EDGES = """
CREATE TABLE IF NOT EXISTS graph_edges (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    label TEXT NOT NULL,
    properties TEXT,
    PRIMARY KEY (source_id, target_id, label)
)
"""

#: Nesting deeper than SQLite's JSON parser accepts (1000) and than
#: PostgreSQL's stack allows (it raises ``stack depth limit exceeded``).
_DEEP = "[" * 100_000 + "]" * 100_000

@dataclass(frozen=True)
class _ReadAsJson5:
    """SQLite's value for a JSON5 document: what ``json_type`` reads from 3.42.0.

    Before 3.42.0 SQLite's reader refuses JSON5, as PostgreSQL's does, and the
    column is NULL.
    """

    value: str


#: ``(properties, SQLite value, PostgreSQL value)``: what the column holds for
#: each document. The rows differing by backend are documents one backend's
#: JSON reader refuses and the other's reads (``graph_edge_order``): the value
#: is what the old read ordered by where it parsed, and NULL where it raised.
DOCUMENTS = [
    (json.dumps({"recorded_at": "2026-07-01T00:00:00+00:00"}),
     "2026-07-01T00:00:00+00:00", "2026-07-01T00:00:00+00:00"),
    ('{"recorded_at": "caf\\u00e9"}', "café", "café"),
    (json.dumps({"recorded_at": 7}), None, None),
    (json.dumps({"recorded_at": None}), None, None),
    (json.dumps({"recorded_at": True}), None, None),
    (json.dumps({"recorded_at": ["2026"]}), None, None),
    (json.dumps({"recorded_at": {"at": "2026"}}), None, None),
    (json.dumps({"other": "2026"}), None, None),
    (None, None, None),
    # Neither backend's reader parses these: both old reads raised.
    ('{"recorded_at": ', None, None),
    ("", None, None),
    (_DEEP, None, None),
    # JSON5, which SQLite's reader parses from 3.42.0 and PostgreSQL's does
    # not. NaN and Infinity are what json.dumps writes for a float that is not
    # finite.
    ('{"recorded_at": "2026", "s": NaN}', _ReadAsJson5("2026"), None),
    ('{"recorded_at": "2026", "s": -Infinity}', _ReadAsJson5("2026"), None),
    ('{recorded_at: "2026"}', _ReadAsJson5("2026"), None),
    ('{"recorded_at": "2026",}', _ReadAsJson5("2026"), None),
    ("{'recorded_at': '2026'}", _ReadAsJson5("2026"), None),
    # JSON, but not an object.
    ("[1]", None, None),
    ('"2026"', None, None),
    ("5", None, None),
    ("null", None, None),
    # PostgreSQL's jsonb refuses these; SQLite reads them. A lone surrogate
    # is stored as its three-byte encoding, which the read carries as bytes.
    ('{"recorded_at": "a\\u0000b"}', "a\x00b", None),
    ('{"recorded_at": "\\ud800"}', "\ud800", None),
    ('{"recorded_at": "2026", "n": 1e999999}', "2026", None),
]


async def _no_schema(database):
    pass


async def _pre_4283_schema(database):
    await database.execute(PRE_4283_GRAPH_EDGES)


class _Location:
    """Where one case's database lives, so it can be opened more than once."""

    def __init__(self, backend: str, target: str) -> None:
        self.backend = backend
        self._target = target
        self._opened: list[AsyncDatabase] = []

    async def open(self, schema_initializer=None) -> AsyncDatabase:
        if self.backend == "sqlite":
            db = await AsyncDatabase.sqlite(self._target, schema_initializer=schema_initializer)
        else:
            db = await AsyncDatabase.postgres(
                self._target, min_pool_size=1, max_pool_size=2,
                schema_initializer=schema_initializer,
            )
        self._opened.append(db)
        return db

    async def close(self) -> None:
        for db in reversed(self._opened):
            await db.close()


@asynccontextmanager
async def _location(backend: str, tmp_path):
    if backend == "sqlite":
        location = _Location("sqlite", str(tmp_path / "kestrel.db"))
        try:
            yield location
        finally:
            await location.close()
        return
    dsn = postgres_test_url()
    if not dsn:
        pytest.skip("TEST_POSTGRES_URL is required for the PostgreSQL case")
    admin = await AsyncDatabase.postgres(
        dsn, min_pool_size=1, max_pool_size=1, schema_initializer=_no_schema
    )
    try:
        # Installed outside the case's schema, so the boot's CREATE EXTENSION
        # cannot put pgvector inside a schema dropped below.
        await pgvector_schema(admin)
        async with disposable_postgres_schema(admin, "edge_order") as schema:
            location = _Location("postgres", with_search_path(dsn, schema))
            try:
                yield location
            finally:
                await location.close()
    finally:
        await admin.close()


@pytest.fixture(
    params=["sqlite", pytest.param("postgres", marks=pytest.mark.native_postgres)]
)
async def location(request, tmp_path):
    async with _location(request.param, tmp_path) as where:
        yield where


@pytest.fixture
async def db(location):
    return await location.open()


async def _stamp(db, source_id, target_id=TARGET, label=LABEL):
    """The edge's column value, read as the store reads it."""
    row = await db.fetchone(
        f"SELECT {edge_order_stamp_select(db.backend_type)} FROM graph_edges "
        "WHERE source_id = ? AND target_id = ? AND label = ?",
        (source_id, target_id, label),
    )
    assert row is not None, f"no edge from {source_id}"
    return edge_order_stamp_from_column(db.backend_type, row[0])


def _expected(dialect, sqlite_value, postgres_value):
    if dialect.backend_type == "postgres":
        return postgres_value
    if isinstance(sqlite_value, _ReadAsJson5):
        return sqlite_value.value if dialect.reads_json5 else None
    return sqlite_value


async def test_the_column_holds_the_string_stamp_and_null_otherwise(db):
    """C1 and C2: one rule, and no document makes an insert or an update fail."""
    dialect = await db.graph_edge_order_dialect()
    for n, (properties, sqlite_value, postgres_value) in enumerate(DOCUMENTS):
        inserted, updated = f"ins:{n:02d}", f"upd:{n:02d}"
        await db.execute(
            "INSERT INTO graph_edges (source_id, target_id, label, properties) "
            "VALUES (?, ?, ?, ?)",
            (inserted, TARGET, LABEL, properties),
        )
        await db.execute(
            "INSERT INTO graph_edges (source_id, target_id, label, properties) "
            "VALUES (?, ?, ?, ?)",
            (updated, TARGET, LABEL, json.dumps({"recorded_at": "stale"})),
        )
        await db.execute(
            "UPDATE graph_edges SET properties = ? "
            "WHERE source_id = ? AND target_id = ? AND label = ?",
            (properties, updated, TARGET, LABEL),
        )
        want = _expected(dialect, sqlite_value, postgres_value)
        assert await _stamp(db, inserted) == want, (n, properties[:40] if properties else None)
        assert await _stamp(db, updated) == want, (n, properties[:40] if properties else None)


async def _owned_node(graph, node_id):
    await graph.add_node(GraphNode(
        node_id=node_id, node_type="src", label=node_id, properties={"agent_id": AGENT}
    ))


def _certificate(migration_id):
    return MigrationCertificate(
        certificate_id=f"cert-{migration_id}",
        migration_id=migration_id,
        source_did="did:source",
        target_did="did:target",
        source_substrate="anthropic:claude",
        target_substrate="openai:gpt",
        source_package_hash="hash",
        verification_score=0.9,
        timestamp="2026-07-01T00:00:00Z",
    )


async def test_every_writer_ends_with_the_derived_stamp(db):
    """C3: each write path into graph_edges, and a forged column value."""
    stamped = lambda value: json.dumps({"recorded_at": value})  # noqa: E731

    # A raw INSERT, and a raw UPDATE of properties.
    await db.execute(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        ("raw", TARGET, LABEL, stamped("2026-01-01")),
    )
    assert await _stamp(db, "raw") == "2026-01-01"
    await db.execute(
        "UPDATE graph_edges SET properties = ? WHERE source_id = ?",
        (stamped("2026-01-02"), "raw"),
    )
    assert await _stamp(db, "raw") == "2026-01-02"
    await db.execute(
        "UPDATE graph_edges SET properties = ? WHERE source_id = ?", (stamped(5), "raw")
    )
    assert await _stamp(db, "raw") is None

    # The graph store's upsert: its insert branch, then its conflict branch
    # (ON CONFLICT DO UPDATE on PostgreSQL, INSERT OR REPLACE on SQLite).
    graph = AsyncGraphStore(db, agent_id=AGENT)
    store = f"src:{AGENT}:store"
    await _owned_node(graph, TARGET)
    await _owned_node(graph, store)
    await graph.add_edge(store, TARGET, LABEL, properties={"recorded_at": "2026-02-01"})
    assert await _stamp(db, store) == "2026-02-01"
    await graph.add_edge(store, TARGET, LABEL, properties={"recorded_at": "2026-02-02"})
    assert await _stamp(db, store) == "2026-02-02"
    await graph.add_edge(store, TARGET, LABEL, properties={"recorded_at": 9})
    assert await _stamp(db, store) is None

    # The identity importer's INSERT and UPDATE of an owned edge, and its
    # migration record.
    importer = IdentityImporter(db)
    await importer._upsert_owned_graph_edge(
        AGENT, source_id="imported", target_id=TARGET, label=LABEL,
        properties=stamped("2026-03-01"),
    )
    assert await _stamp(db, "imported") == "2026-03-01"
    await importer._upsert_owned_graph_edge(
        AGENT, source_id="imported", target_id=TARGET, label=LABEL,
        properties=stamped("2026-03-02"),
    )
    assert await _stamp(db, "imported") == "2026-03-02"
    await importer._upsert_owned_graph_edge(
        AGENT, source_id="imported", target_id=TARGET, label=LABEL
    )
    assert await _stamp(db, "imported") is None
    package = SimpleNamespace(
        source_substrate="test", content_hash="hash", package_version="1"
    )
    await importer._record_migration(AGENT, package, "migration-import")
    assert await _stamp(db, AGENT, "migration-import", "migrated_via") is None

    # The continuity verifier's migration record writes no properties.
    await AuditTrail(db=db).record_migration(
        AGENT, _certificate("migration-verified"),
        ContinuityScore(overall_score=0.9, challenges_passed=9, challenges_total=10),
    )
    assert await _stamp(db, AGENT, "migration-verified", "migrated_via") is None

    # A writer that supplies the column itself ends with the derived value.
    await db.execute(
        "INSERT INTO graph_edges (source_id, target_id, label, properties, recorded_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("forged", TARGET, LABEL, stamped("2026-04-01"), "9999-forged"),
    )
    assert await _stamp(db, "forged") == "2026-04-01"
    await db.execute(
        "INSERT INTO graph_edges (source_id, target_id, label, properties, recorded_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("forged-unstamped", TARGET, LABEL, json.dumps({"n": 1}), "9999-forged"),
    )
    assert await _stamp(db, "forged-unstamped") is None
    await db.execute(
        "UPDATE graph_edges SET recorded_at = ? WHERE source_id = ?",
        ("9999-forged", "forged"),
    )
    assert await _stamp(db, "forged") == "2026-04-01"
    await db.execute(
        "UPDATE graph_edges SET recorded_at = ?, properties = ? WHERE source_id = ?",
        ("9999-forged", stamped("2026-04-02"), "forged"),
    )
    assert await _stamp(db, "forged") == "2026-04-02"


def _python_order(edges):
    """The read's order, computed in Python: a non-string stamp is absent."""

    def stamp(edge):
        value = (edge.properties or {}).get(EDGE_ORDER_PROPERTY)
        return value if isinstance(value, str) else None

    stamped = sorted((e for e in edges if stamp(e) is not None), key=lambda e: e.source_id)
    stamped.sort(key=stamp, reverse=True)
    unstamped = sorted((e for e in edges if stamp(e) is None), key=lambda e: e.source_id)
    return [edge.source_id for edge in stamped + unstamped]


async def _every_page(graph, limit, total):
    """Every page of TARGET's in-edges at ``limit``, failing once one repeats.

    ``total`` is how many edges there are: a read that has returned more has
    read one twice, and one that never ends would never return.
    """
    seen, after = [], None
    while True:
        page = await graph.query_in_edges(
            TARGET, LABEL, order_property=EDGE_ORDER_PROPERTY, limit=limit, after=after
        )
        seen.extend(page)
        assert len(seen) <= total, (
            f"limit {limit}: the read returned {len(seen)} edges of {total}: "
            f"{[edge.source_id for edge in seen]}"
        )
        if len(page) < limit:
            return seen
        after = EdgePagePosition.after(page[-1], EDGE_ORDER_PROPERTY)


async def test_an_upgrade_derives_existing_edges_in_batches(location, monkeypatch):
    """C4: column and triggers first, then a batched backfill, then the index.

    The database is created as every release before #4283 left it, with
    stamped, non-string, unstamped and malformed edges already in it. The
    upgrade walks them three at a time. Before its second batch an edge is
    written into the range its first batch already walked, so only a trigger
    installed before the backfill can derive it. Afterwards every existing
    edge carries its derived stamp, and a non-string stamp still orders as
    absent.
    """
    old = await location.open(schema_initializer=_pre_4283_schema)
    existing = [
        ("m01", json.dumps({"recorded_at": "2026-07-03"})),
        ("m02", json.dumps({"recorded_at": "2026-07-01"})),
        ("m03", json.dumps({"recorded_at": 7})),
        ("m04", json.dumps({"recorded_at": "2026-07-02"})),
        ("m05", None),
        ("m06", '{"recorded_at": '),
        ("m07", json.dumps({"recorded_at": "2026-07-02"})),
        ("m08", json.dumps({"other": "x"})),
        ("m09", json.dumps({"recorded_at": None})),
        ("m10", json.dumps({"recorded_at": "2026-07-04"})),
    ]
    await old.execute_many(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        [(source, TARGET, LABEL, properties) for source, properties in existing],
    )
    marker = edge_order_backfill_marker(await old.graph_edge_order_dialect())
    await old.close()

    monkeypatch.setattr(graph_edge_order, "EDGE_ORDER_BACKFILL_BATCH", 3)
    batches = []
    original_lock = AsyncDatabase.migration_lock

    @asynccontextmanager
    async def watched_lock(self, name):
        if name == marker:
            batches.append(name)
            if len(batches) == 2:
                # Into the walked range: a backfill alone would miss it.
                await self._backend.execute(
                    "INSERT INTO graph_edges (source_id, target_id, label, properties) "
                    "VALUES (?, ?, ?, ?)",
                    ("m00", TARGET, LABEL, json.dumps({"recorded_at": "2026-06-30"})),
                )
        async with original_lock(self, name):
            yield

    monkeypatch.setattr(AsyncDatabase, "migration_lock", watched_lock)
    db = await location.open()
    monkeypatch.setattr(AsyncDatabase, "migration_lock", original_lock)

    # The ten existing rows walked three at a time, the last batch short. The
    # edge written behind the walk was never walked.
    assert len(batches) == 4
    assert await db.fetchone("SELECT 1 FROM schema_backfills WHERE name = ?", (marker,))
    stamps = {
        row[0]: row[1]
        for row in await db.fetchall("SELECT source_id, recorded_at FROM graph_edges")
    }
    assert stamps == {
        "m00": "2026-06-30", "m01": "2026-07-03", "m02": "2026-07-01", "m03": None,
        "m04": "2026-07-02", "m05": None, "m06": None, "m07": "2026-07-02",
        "m08": None, "m09": None, "m10": "2026-07-04",
    }
    # The read decodes each edge's properties, which the malformed one has
    # none of; the column was derived for it, and it leaves before the read.
    await db.execute("DELETE FROM graph_edges WHERE source_id = ?", ("m06",))
    graph = AsyncGraphStore(db)
    expected = ["m10", "m01", "m04", "m07", "m02", "m00", "m03", "m05", "m08", "m09"]
    assert _python_order(await graph.get_edges(TARGET, direction="in")) == expected
    for limit in (1, 2, 3, 20):
        seen = await _every_page(graph, limit, len(expected))
        assert [e.source_id for e in seen] == expected, limit

    # A later boot finds everything in place and takes no migration lock.
    taken = []

    @asynccontextmanager
    async def any_lock(self, name):
        taken.append(name)
        async with original_lock(self, name):
            yield

    monkeypatch.setattr(AsyncDatabase, "migration_lock", any_lock)
    await db.ensure_graph_edge_order()
    assert taken == []


async def _installed(db):
    triggers = await db._trigger_family(EDGE_ORDER_NAME_PREFIX, "graph_edges")
    functions = await db._function_family(EDGE_ORDER_NAME_PREFIX)
    return triggers, set(functions)


async def test_a_superseded_rule_is_retired_and_its_edges_derived_again(db):
    """Objects of another rule are dropped, and the current rule's backfill reruns.

    A database that ran a different rule holds that rule's triggers (here one
    that writes a constant) and its backfill marker, not this one's. The next
    boot installs the current objects, retires the others, and derives every
    existing edge again.
    """
    dialect = await db.graph_edge_order_dialect()
    mechanism = edge_order_mechanism(dialect)
    wanted = (
        {obj.name for obj in mechanism if obj.kind == "trigger"},
        {obj.name for obj in mechanism if obj.kind == "function"},
    )
    assert await _installed(db) == wanted
    stale = f"{EDGE_ORDER_NAME_PREFIX}stamp_00000000"
    if db.backend_type == "postgres":
        await db.execute(
            f"CREATE FUNCTION {stale}() RETURNS trigger LANGUAGE plpgsql AS "
            "$s$ BEGIN NEW.recorded_at := 'stale'; RETURN NEW; END; $s$"
        )
        await db.execute(
            f"CREATE FUNCTION {EDGE_ORDER_NAME_PREFIX}value_00000000(document text) "
            "RETURNS text LANGUAGE sql AS $s$ SELECT 'stale' $s$"
        )
        await db.execute(
            f"CREATE TRIGGER {stale} BEFORE INSERT OR UPDATE ON graph_edges "
            f"FOR EACH ROW EXECUTE FUNCTION {stale}()"
        )
    else:
        await db.execute(
            f"CREATE TRIGGER {stale} AFTER INSERT ON graph_edges FOR EACH ROW "
            "BEGIN UPDATE graph_edges SET recorded_at = 'stale' "
            "WHERE source_id = NEW.source_id AND target_id = NEW.target_id "
            "AND label = NEW.label; END"
        )
    for obj in mechanism:
        if obj.kind == "trigger":
            await db.execute(db._drop_trigger_sql(obj.name, "graph_edges"))
    await db.execute(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        ("written-under-stale", TARGET, LABEL, json.dumps({"recorded_at": "2026-05-01"})),
    )
    assert await _stamp(db, "written-under-stale") == "stale"
    await db.execute(
        "DELETE FROM schema_backfills WHERE name = ?",
        (edge_order_backfill_marker(dialect),),
    )

    await db.ensure_graph_edge_order()

    assert await _installed(db) == wanted
    assert await _stamp(db, "written-under-stale") == "2026-05-01"
    await db.execute(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        ("written-after", TARGET, LABEL, json.dumps({"recorded_at": "2026-05-02"})),
    )
    assert await _stamp(db, "written-after") == "2026-05-02"


async def test_the_read_refuses_any_other_order(db):
    """Only ``recorded_at`` is served; no other property is read from the JSON."""
    graph = AsyncGraphStore(db)
    for other in ("created_at", "recorded_at ", "Recorded_At", None):
        with pytest.raises(ValueError, match="order_property must be 'recorded_at'"):
            await graph.query_in_edges(TARGET, LABEL, order_property=other, limit=1)
        with pytest.raises(ValueError, match="order_property must be 'recorded_at'"):
            EdgePagePosition.after(
                Edge("s", TARGET, LABEL, {"created_at": "2026"}), other
            )
    # A position is cut only from an edge the read returned, never from an
    # edge's properties.
    with pytest.raises(ValueError, match="query_in_edges"):
        EdgePagePosition.after(
            Edge("s", TARGET, LABEL, {EDGE_ORDER_PROPERTY: "2026"}), EDGE_ORDER_PROPERTY
        )
    assert EdgePagePosition.after(
        InEdge("s", TARGET, LABEL, {EDGE_ORDER_PROPERTY: "2026"}, stamp=None),
        EDGE_ORDER_PROPERTY,
    ) == EdgePagePosition(stamp=None, source_id="s")


#: In-edges whose documents Python's ``json.loads`` reads, so the read can
#: return them, including every document the two backends' readers disagree
#: on. A stamp derived again in Python disagrees with the column on these: on
#: PostgreSQL ``b`` to ``j`` are unstamped while Python reads a string stamp,
#: and on SQLite ``m`` to ``o`` have properties that are not an object.
PAGED_DOCUMENTS = [
    ("a", json.dumps({"recorded_at": "2025-01-01"})),
    ("b", '{"recorded_at": "2026-01-01", "score": NaN}'),
    ("c", '{"recorded_at": "2026-01-01", "score": Infinity}'),
    ("d", '{"recorded_at": "2026-01-01", "score": -Infinity}'),
    ("e", json.dumps({"recorded_at": "2026-01-01"})),
    ("f", '{"recorded_at": "a\\u0000b"}'),
    ("g", '{"recorded_at": "a\\u0000a"}'),
    ("h", '{"recorded_at": "\\ud800"}'),
    ("i", '{"recorded_at": "\\udfff\\ud800"}'),
    ("j", '{"recorded_at": "2024-01-01", "n": 1e999999}'),
    ("k", json.dumps({"recorded_at": 7})),
    ("l", None),
    ("m", "[1]"),
    ("n", '"2026"'),
    ("o", "null"),
    ("p", json.dumps({"recorded_at": "2025-01-01"})),
    ("q", json.dumps({"other": 1})),
]


def _column_order(stamps):
    """The read's order over column values: newest first by code point, unstamped last."""

    def code_points(stamp):
        return stamp.encode("utf-8", "surrogatepass")

    stamped = sorted((source for source, stamp in stamps.items() if stamp is not None))
    stamped.sort(key=lambda source: code_points(stamps[source]), reverse=True)
    unstamped = sorted(source for source, stamp in stamps.items() if stamp is None)
    return stamped + unstamped


async def test_every_page_is_cut_from_the_column_and_the_read_ends(db):
    """A page position is the stamp the database ordered by, on every document.

    Before this, the position was derived again in Python from the edge's
    properties. Where that disagreed with the column, the next page started
    before edges already read, and the read cycled for ever (``a``, ``b``,
    ``a``, ``b`` on both backends at limit 1, with ``b`` carrying a NaN).
    Every edge here is read exactly once, in the column's order, and the read
    ends, at limits 1, 2 and 3.
    """
    await db.execute_many(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        [(source, TARGET, LABEL, properties) for source, properties in PAGED_DOCUMENTS],
    )
    graph = AsyncGraphStore(db)
    stamps = {source: await _stamp(db, source) for source, _ in PAGED_DOCUMENTS}
    # The documents the backends disagree on are where the two rules diverged.
    if db.backend_type == "postgres":
        assert all(stamps[source] is None for source in "bcdfghij"), stamps
    else:
        assert stamps["f"] == "a\x00b" and stamps["h"] == "\ud800", stamps
        assert stamps["i"] == "\udfff\ud800" and stamps["j"] == "2024-01-01", stamps
        if (await db.graph_edge_order_dialect()).reads_json5:
            assert stamps["b"] == stamps["c"] == stamps["d"] == "2026-01-01", stamps
    expected = _column_order(stamps)

    whole = await graph.query_in_edges(
        TARGET, LABEL, order_property=EDGE_ORDER_PROPERTY, limit=100
    )
    assert [edge.source_id for edge in whole] == expected
    assert {edge.source_id: edge.stamp for edge in whole} == stamps
    for limit in (1, 2, 3):
        seen = await _every_page(graph, limit, len(PAGED_DOCUMENTS))
        assert [edge.source_id for edge in seen] == expected, limit


async def test_a_database_another_sqlite_library_booted_is_derived_again(tmp_path):
    """The SQLite DDL is rendered for the library that runs it.

    A database last booted by a library on the other side of 3.42.0 carries
    that library's triggers and backfill marker. A trigger calling a function
    this library lacks would fail every write, and one rendered for the
    other reader orders JSON5 documents by its rule, not this library's. The
    next boot replaces them and derives every edge again.
    """
    db = await AsyncDatabase.sqlite(str(tmp_path / "kestrel.db"))
    try:
        current = await db.graph_edge_order_dialect()
        if not current.reads_json5:
            pytest.skip(
                f"SQLite {current.sqlite_version} cannot run the 3.42.0 mechanism, "
                "so it cannot stand in for the database such a library left"
            )
        # What a pre-3.42.0 library leaves: its own triggers and marker.
        other = EdgeOrderDialect("sqlite", (3, 41, 2))
        for obj in edge_order_mechanism(current):
            await db.execute(db._drop_trigger_sql(obj.name, "graph_edges"))
        for obj in edge_order_mechanism(other):
            await db.execute(obj.ddl)
        await db.execute(
            "DELETE FROM schema_backfills WHERE name = ?",
            (edge_order_backfill_marker(current),),
        )
        await db.execute(
            "INSERT INTO schema_backfills (name) VALUES (?)",
            (edge_order_backfill_marker(other),),
        )
        nan = '{"recorded_at": "2026-01-01", "score": NaN}'
        await db.execute(
            "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
            ("before", TARGET, LABEL, nan),
        )
        assert await _stamp(db, "before") is None

        await db.ensure_graph_edge_order()

        triggers = await db._trigger_family(EDGE_ORDER_NAME_PREFIX, "graph_edges")
        assert triggers == {
            obj.name for obj in edge_order_mechanism(current) if obj.kind == "trigger"
        }
        assert await _stamp(db, "before") == "2026-01-01"
        await db.execute(
            "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
            ("after", TARGET, LABEL, nan),
        )
        assert await _stamp(db, "after") == "2026-01-01"
    finally:
        await db.close()


async def _seed_for_plans(db):
    """A target with many owned in-edges, stamped and not, beside other targets."""
    stamped = [
        (f"src:{n:04d}", TARGET, LABEL, json.dumps({"recorded_at": f"2026-07-01T00:{n // 60:02d}:{n % 60:02d}"}))
        for n in range(400)
    ]
    unstamped = [(f"src:{n:04d}", TARGET, LABEL, json.dumps({"n": n})) for n in range(400, 600)]
    others = [
        (f"src:{n:04d}", f"concept:{AGENT}:other{n % 20}", LABEL,
         json.dumps({"recorded_at": "2026-07-01"}))
        for n in range(600)
    ]
    rows = stamped + unstamped + others
    await db.execute_many(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        rows,
    )
    await db.execute_many(
        "INSERT INTO graph_edge_owners (source_id, target_id, label, agent_id) "
        "VALUES (?, ?, ?, ?)",
        [(s, t, label, AGENT) for s, t, label, _ in rows],
    )
    for table in ("graph_edges", "graph_edge_owners"):
        await db.execute(f"ANALYZE {table}")


async def test_every_page_statement_is_an_index_walk_with_no_sort(db, monkeypatch):
    """C5: each statement the read issues seeks the new index and does not sort.

    The plans are of the SQL the store itself runs, captured as it runs it:
    the first page, a page past a stamped edge, a page that crosses from the
    stamped edges to the unstamped ones (two statements), and a page past an
    unstamped edge.
    """
    await _seed_for_plans(db)
    graph = AsyncGraphStore(db, agent_id=AGENT)
    issued = []
    original_fetchall = db.fetchall

    async def recording_fetchall(sql, params=(), *args, **kwargs):
        if "FROM graph_edges" in sql:
            issued.append((sql, tuple(params)))
        return await original_fetchall(sql, params, *args, **kwargs)

    monkeypatch.setattr(db, "fetchall", recording_fetchall)
    read = lambda after: graph.query_in_edges(  # noqa: E731
        TARGET, LABEL, order_property=EDGE_ORDER_PROPERTY, limit=10, after=after
    )
    first = await read(None)
    past_stamped = await read(EdgePagePosition.after(first[-1], EDGE_ORDER_PROPERTY))
    oldest_stamped = EdgePagePosition(stamp="2026-07-01T00:00:03", source_id="src:0003")
    crossing = await read(oldest_stamped)
    past_unstamped = await read(EdgePagePosition.after(crossing[-1], EDGE_ORDER_PROPERTY))
    monkeypatch.setattr(db, "fetchall", original_fetchall)

    assert [e.source_id for e in first] == [f"src:{n:04d}" for n in range(399, 389, -1)]
    assert [e.source_id for e in past_stamped] == [f"src:{n:04d}" for n in range(389, 379, -1)]
    assert [e.source_id for e in crossing] == (
        ["src:0002", "src:0001", "src:0000"] + [f"src:{n:04d}" for n in range(400, 407)]
    )
    assert [e.source_id for e in past_unstamped] == [f"src:{n:04d}" for n in range(407, 417)]
    assert len(issued) == 5, [sql for sql, _ in issued]

    for sql, params in issued:
        order = sql.split("ORDER BY", 1)[1]
        assert "properties" not in order and "recorded_at" in order, sql
        if db.backend_type == "postgres":
            rows = await db.fetchall("EXPLAIN " + sql, params)
            plan = "\n".join(str(row[0]) for row in rows)
            assert f"Scan using {EDGE_ORDER_INDEX}_" in plan, plan
            assert "Sort" not in plan, plan
        else:
            rows = await db.fetchall("EXPLAIN QUERY PLAN " + sql, params)
            plan = "\n".join(str(row[-1]) for row in rows)
            assert f"SEARCH graph_edges USING INDEX {EDGE_ORDER_INDEX}_" in plan, plan
            assert "TEMP B-TREE" not in plan, plan
