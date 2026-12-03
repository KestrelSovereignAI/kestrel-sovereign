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

import asyncio
import json
import random
import re
import string
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from kestrel_sovereign.endpoints.database import query_database_table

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
from kestrel_sovereign.storage.db.interface import QueryError, TransactionError
from kestrel_sovereign.storage.graph_edge_order import (
    EDGE_ORDER_INDEX,
    EDGE_ORDER_MAX_STAMP_BYTES,
    EDGE_ORDER_MECHANISM_LOCK,
    EDGE_ORDER_NAME_PREFIX,
    EDGE_ORDER_PROPERTY,
    edge_order_backfill_marker,
    edge_order_derived_sql,
    edge_order_mechanism,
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

#: Nesting deeper than any SQLite library's JSON parser accepts (1000 levels
#: from 3.45.1, 2000 on 3.35.5 to 3.40.0) and than PostgreSQL's stack allows
#: (it raises ``stack depth limit exceeded``).
_DEEP = "[" * 100_000 + "]" * 100_000


def _incompressible(length: int, seed: int) -> str:
    """``length`` random letters and digits: ASCII text PostgreSQL cannot compress.

    PostgreSQL compresses a long value before it indexes it. Text it cannot
    compress reaches an index at its full length, which is what the btree's
    row cap measures. Seeded, so every run writes the same text.
    """
    return "".join(random.Random(seed).choices(string.ascii_letters + string.digits, k=length))


#: The stamp bound of rv-4283-5, in UTF-8 bytes: ``(stamp, kept)``. A string
#: of at most 64 bytes is a stamp and a longer one orders as unstamped, on both
#: backends. Counted in bytes, never characters: "é" is two bytes, "€" three
#: and "😀" four, so several strings below hold fewer than 64 characters and
#: more than 64 bytes. The 6000-byte ASCII stamp cannot be compressed: were it
#: a stamp, its index row would pass PostgreSQL's 2,704-byte btree cap and the
#: write would fail at the index.
STAMP_BOUND = [
    ("a" * 63, True),
    ("a" * 64, True),
    ("a" * 65, False),
    (_incompressible(6000, 6000), False),
    ("é" * 31 + "a", True),  # 63 bytes, 32 characters
    ("é" * 32, True),  # 64 bytes, 32 characters
    ("é" * 32 + "a", False),  # 65 bytes, 33 characters
    ("é" * 33, False),  # 66 bytes, 33 characters
    ("€" * 21 + "a", True),  # 64 bytes, 22 characters
    ("€" * 22, False),  # 66 bytes, 22 characters
    ("\U0001F600" * 16, True),  # 64 bytes, 16 characters
    ("\U0001F600" * 16 + "a", False),  # 65 bytes, 17 characters
    ("é" * 3000, False),  # 6000 bytes, 3000 characters
]
assert [len(stamp.encode("utf-8")) for stamp, _ in STAMP_BOUND] == [
    63, 64, 65, 6000, 63, 64, 65, 66, 64, 66, 64, 65, 6000
]
assert all(
    (len(stamp.encode("utf-8")) <= EDGE_ORDER_MAX_STAMP_BYTES) == kept
    for stamp, kept in STAMP_BOUND
)

#: A stamped object nested 1501 levels deep: inside the limit of SQLite 3.40.0
#: and earlier, past the limit of 3.45.1 and later.
_NESTED_1501 = '{"recorded_at": "2026", "d": ' + "[" * 1500 + "]" * 1500 + "}"


@dataclass(frozen=True)
class _ReadByLibrary:
    """SQLite's value for a document whose value differs by SQLite library.

    The rule is the same on every library, but the libraries' JSON functions
    disagree on two classes of document (``STORAGE_ARCHITECTURE.md``):
    ``json_valid``'s nesting limit, and ``json_extract`` on a string holding
    an escaped NUL, which 3.40.0 and earlier end at the NUL. The column holds
    what this library gives, which must be one of ``allowed``: the value from
    3.45.1 on first, then the value up to 3.40.0.
    """

    allowed: tuple


#: ``(properties, SQLite value, PostgreSQL value)``: what the column holds for
#: each document. The rows differing by backend are documents one backend
#: refuses as JSON and the other accepts (``graph_edge_order``): the value is
#: the string stamp where the backend accepts the document, and NULL where it
#: refuses it.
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
    # Neither backend accepts these: both old reads raised.
    ('{"recorded_at": ', None, None),
    ("", None, None),
    (_DEEP, None, None),
    # JSON5, which neither backend accepts. SQLite's json_type reads it from
    # 3.42.0, so the old read ordered these as stamped there; one-argument
    # json_valid refuses them on every library (rv-4283-3). NaN and Infinity
    # are what json.dumps writes for a float that is not finite.
    ('{"recorded_at": "2026", "s": NaN}', None, None),
    ('{"recorded_at": "2026", "s": Infinity}', None, None),
    ('{"recorded_at": "2026", "s": -Infinity}', None, None),
    ('{recorded_at: "2026"}', None, None),
    ('{"recorded_at": "2026",}', None, None),
    ("{'recorded_at': '2026'}", None, None),
    ('{"recorded_at": "a\tb"}', None, None),
    # JSON, but not an object.
    ("[1]", None, None),
    ('"2026"', None, None),
    ("5", None, None),
    ("null", None, None),
    # PostgreSQL's jsonb refuses these; SQLite accepts them.
    ('{"recorded_at": "a\\u0000b"}', _ReadByLibrary(("a\x00b", "a")), None),
    ('{"recorded_at": "2026", "s": "\\ud800"}', "2026", None),
    ('{"recorded_at": "2026", "n": 1e999999}', "2026", None),
    # A stamp holding a lone surrogate: jsonb refuses the document, and
    # SQLite, which decodes the escape to three bytes that are not UTF-8,
    # refuses the value, so the column holds only text a reader can decode.
    ('{"recorded_at": "\\ud800"}', None, None),
    ('{"recorded_at": "2026\\udfff"}', None, None),
    ('{"recorded_at": "\\udfff\\ud800"}', None, None),
    ('{"recorded_at": "\\ud800\\u0041"}', None, None),
    # Not a lone surrogate: a pair is one character, U+1F600; U+D55C's
    # encoding begins with the byte ED; U+06C0's, the byte DB, follows ``~``,
    # a byte ending in E, so the hex holds EDB at an odd offset.
    ('{"recorded_at": "\\ud83d\\ude00"}', "\U0001F600", "\U0001F600"),
    ('{"recorded_at": "~\\u06c0"}', "~\u06c0", "~\u06c0"),
    ('{"recorded_at": "\\ud55c"}', "\ud55c", "\ud55c"),
    # PostgreSQL reads this depth; SQLite from 3.45.1 refuses it.
    (_NESTED_1501, _ReadByLibrary((None, "2026")), "2026"),
    # The stamp bound, as json.dumps writes each stamp (escaping every
    # character outside ASCII), and as raw UTF-8.
    *(
        (json.dumps({"recorded_at": stamp}, ensure_ascii=ascii_only),)
        + ((stamp,) * 2 if kept else (None, None))
        for stamp, kept in STAMP_BOUND
        for ascii_only in (True, False)
    ),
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
    """The edge's column value, read as text, as the store reads it."""
    row = await db.fetchone(
        "SELECT recorded_at FROM graph_edges "
        "WHERE source_id = ? AND target_id = ? AND label = ?",
        (source_id, target_id, label),
    )
    assert row is not None, f"no edge from {source_id}"
    return row[0]


async def _library_reads(db, properties, allowed):
    """What this SQLite library's ``json_valid`` and ``json_extract`` give.

    Asserted to be one of ``allowed``, the values the measured libraries give.
    """
    row = await db.fetchone(
        "SELECT CASE WHEN json_valid(?) THEN json_extract(?, '$.recorded_at') END",
        (properties, properties),
    )
    value = row[0]
    assert value in allowed, (value, allowed)
    return value


async def _expected(db, properties, sqlite_value, postgres_value):
    if db.backend_type == "postgres":
        return postgres_value
    if isinstance(sqlite_value, _ReadByLibrary):
        return await _library_reads(db, properties, sqlite_value.allowed)
    return sqlite_value


async def _backfill_derives(db, properties):
    """What the backfill's derivation gives ``properties``, evaluated directly.

    The backfill writes the column with an ``UPDATE`` that fires the update
    trigger, which derives the value again, so an upgrade cannot show that
    the backfill's own derivation applies the rule: this asks it directly.
    """
    derived = edge_order_derived_sql(db.backend_type, "?")
    row = await db.fetchone(f"SELECT {derived}", (properties,) * derived.count("?"))
    return row[0]


async def test_the_column_holds_the_string_stamp_and_null_otherwise(db):
    """C1 and C2: one rule, and no document makes an insert or an update fail.

    The triggers and the backfill apply the one rule: each document's column
    value, derived on insert and on update, is what the backfill derives.
    That includes the stamp bound of rv-4283-5 (``STAMP_BOUND``).
    """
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
        want = await _expected(db, properties, sqlite_value, postgres_value)
        shown = (n, properties[:40] if properties else None)
        assert await _stamp(db, inserted) == want, shown
        assert await _stamp(db, updated) == want, shown
        assert await _backfill_derives(db, properties) == want, shown
    if db.backend_type == "sqlite":
        # SQLite stores what a writer binds, bytes included; PostgreSQL's TEXT
        # column takes no bytes. A BLOB holding JSON text is read as that text.
        for source, blob, want in (
            ("blob-json", b'{"recorded_at": "2026"}', "2026"),
            ("blob-other", b"\x00\x01", None),
            ("blob-short", b'{"ab":1}', None),
        ):
            await db.execute(
                "INSERT INTO graph_edges (source_id, target_id, label, properties) "
                "VALUES (?, ?, ?, ?)",
                (source, TARGET, LABEL, blob),
            )
            assert await _stamp(db, source) == want, source
            assert await _backfill_derives(db, blob) == want, source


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


async def test_only_postgresql_shows_the_derived_value_to_the_writing_statement(db):
    """Where the derived value is visible to the statement that wrote the row.

    On PostgreSQL the ``BEFORE`` trigger sets it before the row is written, so
    ``RETURNING`` reports it. On SQLite the ``AFTER`` trigger corrects the row
    once it is written, so ``RETURNING`` reports what the statement wrote: the
    writer's own value; for an INSERT that does not name the column, its
    default, NULL; for an UPDATE that does not name it, the previous value. On
    both, the row holds the derived value once the statement has finished
    (``STORAGE_ARCHITECTURE.md``).
    """
    postgres = db.backend_type == "postgres"
    async with db.transaction():
        inserted = await db.fetchone(
            "INSERT INTO graph_edges (source_id, target_id, label, properties, recorded_at) "
            "VALUES (?, ?, ?, ?, ?) RETURNING recorded_at",
            ("returning", TARGET, LABEL, json.dumps({"recorded_at": "2026-08-01"}), "forged"),
        )
    assert inserted[0] == ("2026-08-01" if postgres else "forged")
    assert await _stamp(db, "returning") == "2026-08-01"
    async with db.transaction():
        updated = await db.fetchone(
            "UPDATE graph_edges SET properties = ? WHERE source_id = ? RETURNING recorded_at",
            (json.dumps({"recorded_at": "2026-08-02"}), "returning"),
        )
    assert updated[0] == ("2026-08-02" if postgres else "2026-08-01")
    assert await _stamp(db, "returning") == "2026-08-02"
    async with db.transaction():
        unnamed = await db.fetchone(
            "INSERT INTO graph_edges (source_id, target_id, label, properties) "
            "VALUES (?, ?, ?, ?) RETURNING recorded_at",
            ("unnamed", TARGET, LABEL, json.dumps({"recorded_at": "2026-08-03"})),
        )
    assert unnamed[0] == ("2026-08-03" if postgres else None)
    assert await _stamp(db, "unnamed") == "2026-08-03"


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
    marker = edge_order_backfill_marker()
    await old.close()

    monkeypatch.setattr(graph_edge_order, "EDGE_ORDER_BACKFILL_BATCH", 3)
    batches = []
    written_behind = []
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
                # Read before the backfill's next batch runs: only a trigger
                # can have derived it yet.
                row = await self._backend.fetch_one(
                    "SELECT recorded_at FROM graph_edges WHERE source_id = ?", ("m00",)
                )
                written_behind.append(row[0])
        async with original_lock(self, name):
            yield

    monkeypatch.setattr(AsyncDatabase, "migration_lock", watched_lock)
    db = await location.open()
    monkeypatch.setattr(AsyncDatabase, "migration_lock", original_lock)

    # The ten existing rows walked three at a time, the last batch short. The
    # edge written behind the walk was derived by the trigger when it was
    # written, before the next batch ran.
    assert len(batches) == 4
    assert written_behind == ["2026-06-30"]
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


async def test_an_existing_over_long_stamp_is_backfilled_unstamped_and_the_index_builds(
    location,
):
    """rv-4283-5: edges an older release wrote with long stamps do not stop the boot.

    The database is created as every release before #4283 left it, holding an
    edge for each stamp of ``STAMP_BOUND``: 63, 64, 65 and 6000 bytes, ASCII
    and multi-byte. On PostgreSQL the 6000-byte ASCII stamp is text the server
    cannot compress: backfilled as a stamp, its index row would pass the
    btree's 2,704-byte cap and ``CREATE INDEX`` would fail on every boot. The
    backfill derives every stamp over 64 bytes as NULL, the index is built,
    and those edges order as unstamped.
    """
    old = await location.open(schema_initializer=_pre_4283_schema)
    existing = {f"m{n:02d}": stamp for n, (stamp, _) in enumerate(STAMP_BOUND)}
    await old.execute_many(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        [
            (source, TARGET, LABEL, json.dumps({"recorded_at": stamp}))
            for source, stamp in existing.items()
        ],
    )
    await old.close()

    db = await location.open()
    want = {
        source: stamp if kept else None
        for (source, stamp), (_, kept) in zip(existing.items(), STAMP_BOUND)
    }
    assert {source: await _stamp(db, source) for source in existing} == want
    assert len(await db._index_family(EDGE_ORDER_INDEX, "graph_edges")) == 1
    graph = AsyncGraphStore(db)
    expected = _column_order(want)
    for limit in (1, 2, 3, 100):
        seen = await _every_page(graph, limit, len(expected))
        assert [edge.source_id for edge in seen] == expected, limit
        assert {edge.source_id: edge.stamp for edge in seen} == want, limit


#: PostgreSQL's btree index row cap on its default 8 kB page, in bytes.
_BTREE_ROW_CAP = 2704


async def _refused_by(db, source_id, properties, *, target=TARGET, label=LABEL):
    """The index whose row cap refuses this edge's insert, or None when it is written."""
    try:
        await db.execute(
            "INSERT INTO graph_edges (source_id, target_id, label, properties) "
            "VALUES (?, ?, ?, ?)",
            (source_id, target, label, properties),
        )
    except QueryError as error:
        assert getattr(error.__cause__, "sqlstate", None) == "54000", repr(error)
        refused = re.search(rf'maximum {_BTREE_ROW_CAP} for index "([^"]+)"', str(error))
        assert refused, str(error)
        return refused.group(1)
    return None


#: A 64-byte stamp, the longest the column holds, and no stamp.
_LONGEST_STAMP = json.dumps({"recorded_at": "s" * EDGE_ORDER_MAX_STAMP_BYTES})
_NO_STAMP = json.dumps({"other": 1})


@pytest.mark.native_postgres
async def test_a_key_at_the_window_edge_writes_or_fails_by_the_index_name(postgres_location):
    """PostgreSQL: the named exception of rv-4283-5, pinned at the window's edges.

    The index holds the whole key (``target_id``, ``label`` and ``source_id``)
    as well as the stamp, so an edge whose key is within about 64 bytes of the
    btree's 2,704-byte row cap fits the primary key and fails this index
    (#4357). With this case's target (33 bytes) and label (8), a row of this
    index is an 8-byte header (16 with the null bitmap of an unstamped edge),
    then the target, the label and the stamp, each behind a 1-byte length,
    then the source behind a 4-byte length aligned to 4: the source plus 120
    bytes with a 64-byte stamp, plus 64 with none. A primary-key row is the
    source plus 55. Each row is rounded up to 8 and refused past 2,704. So:

    - with a 64-byte stamp, a 2,584-byte source writes, 2,585 to 2,649 fit the
      primary key and fail this index, and 2,650 fails the primary key;
    - unstamped, 2,640 writes and 2,641 to 2,649 fail this index.
    """
    # The lengths below are this target's and label's.
    assert (len(TARGET.encode("utf-8")), len(LABEL.encode("utf-8"))) == (33, 8)
    db = await postgres_location.open()
    (index,) = await db._index_family(EDGE_ORDER_INDEX, "graph_edges")
    (primary_key,) = await db.fetchone(
        "SELECT conindid::regclass::text FROM pg_constraint "
        "WHERE conrelid = 'graph_edges'::regclass AND contype = 'p'"
    )
    cases = [
        (_LONGEST_STAMP, 2584, None),
        (_LONGEST_STAMP, 2585, index),
        (_LONGEST_STAMP, 2649, index),
        (_LONGEST_STAMP, 2650, primary_key),
        (_NO_STAMP, 2640, None),
        (_NO_STAMP, 2641, index),
        (_NO_STAMP, 2649, index),
        (_NO_STAMP, 2650, primary_key),
    ]
    outcomes = [
        (properties, length, await _refused_by(db, _incompressible(length, n), properties))
        for n, (properties, length, _) in enumerate(cases)
    ]
    assert outcomes == cases
    assert await _stamp(db, _incompressible(2584, 0)) == "s" * EDGE_ORDER_MAX_STAMP_BYTES


#: The longest key ``STORAGE_ARCHITECTURE.md``'s pre-upgrade check lets through.
_PRE_UPGRADE_KEY_BYTES = 2613


@pytest.mark.native_postgres
async def test_the_pre_upgrade_check_is_the_smallest_failing_key(postgres_location):
    """PostgreSQL: a key of 2,613 bytes fits in its widest shape, and 2,614 does not.

    The shape with the most overhead: a target past 126 bytes (4-byte length),
    a label that then needs 3 bytes of alignment and leaves the source needing
    3 more, and a 64-byte stamp. The document's query is the one pinned here.
    """
    root = Path(__file__).resolve().parents[2]
    document = root / "docs/architecture/storage/STORAGE_ARCHITECTURE.md"
    assert document.read_text(encoding="utf-8").count(
        "octet_length(target_id) + octet_length(label) + octet_length(source_id) "
        f"> {_PRE_UPGRADE_KEY_BYTES};"
    ) == 1
    db = await postgres_location.open()
    (index,) = await db._index_family(EDGE_ORDER_INDEX, "graph_edges")
    target, label = _incompressible(129, 1), _incompressible(400, 2)
    fits = _PRE_UPGRADE_KEY_BYTES - 129 - 400
    for n, (source, refused_by) in enumerate([(fits, None), (fits + 1, index)], 3):
        assert await _refused_by(
            db, _incompressible(source, n), _LONGEST_STAMP, target=target, label=label
        ) == refused_by, source


async def _pre_4283_edges(location, edges):
    """Write ``(source_id, properties)`` edges into a pre-#4283 ``graph_edges``."""
    old = await location.open(schema_initializer=_pre_4283_schema)
    await old.execute_many(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        [(source, TARGET, LABEL, properties) for source, properties in edges],
    )
    return old


@pytest.mark.native_postgres
async def test_an_existing_key_in_the_window_stops_every_boot(postgres_location, tmp_path):
    """PostgreSQL: an edge in the window, written before #4283, stops every boot.

    The backfill derives its stamp and commits, then ``CREATE INDEX`` fails by
    the index's name, on this boot and the next: there is no degraded boot.
    A database whose longest key is at the window's edge boots and builds the
    index. (Each side has a database of its own: a deleted row is still
    indexed while any transaction that could see it is open, so removing it
    and booting again would depend on what else the server is running.)
    """
    assert (len(TARGET.encode("utf-8")), len(LABEL.encode("utf-8"))) == (33, 8)
    at_edge, in_window = _incompressible(2584, 1), _incompressible(2585, 2)
    old = await _pre_4283_edges(
        postgres_location, [(at_edge, _LONGEST_STAMP), (in_window, _LONGEST_STAMP)]
    )
    for _ in range(2):
        with pytest.raises(TransactionError) as stopped:
            await postgres_location.open()
        cause = stopped.value
        while cause is not None and getattr(cause, "sqlstate", None) != "54000":
            cause = cause.__cause__
        assert cause is not None, repr(stopped.value)
        assert re.search(
            rf'maximum {_BTREE_ROW_CAP} for index "{EDGE_ORDER_INDEX}_[0-9a-f]{{8}}"',
            str(stopped.value),
        ), str(stopped.value)
    assert {
        row[0]: row[1]
        for row in await old.fetchall("SELECT source_id, recorded_at FROM graph_edges")
    } == {at_edge: "s" * EDGE_ORDER_MAX_STAMP_BYTES, in_window: "s" * EDGE_ORDER_MAX_STAMP_BYTES}
    assert not await old._index_family(EDGE_ORDER_INDEX, "graph_edges")

    async with _location("postgres", tmp_path) as clean:
        await _pre_4283_edges(clean, [(at_edge, _LONGEST_STAMP)])
        db = await clean.open()
        assert len(await db._index_family(EDGE_ORDER_INDEX, "graph_edges")) == 1
        assert await _stamp(db, at_edge) == "s" * EDGE_ORDER_MAX_STAMP_BYTES


async def _installed(db):
    triggers = await db._trigger_family(EDGE_ORDER_NAME_PREFIX, "graph_edges")
    functions = await db._function_family(EDGE_ORDER_NAME_PREFIX)
    return triggers, functions


def _wanted(db):
    mechanism = edge_order_mechanism(db.backend_type)
    return (
        {obj.name for obj in mechanism if obj.kind == "trigger"},
        {(obj.name, obj.arguments) for obj in mechanism if obj.kind == "function"},
    )


async def _overloads(db, name):
    """How many functions in the case's schema are called ``name``, counted directly."""
    row = await db.fetchone(
        "SELECT count(*) FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
        "WHERE n.nspname = current_schema() AND p.proname = ?",
        (name,),
    )
    return row[0]


async def _marker_present(db, marker=None):
    return await db.fetchone(
        "SELECT 1 FROM schema_backfills WHERE name = ?",
        (marker or edge_order_backfill_marker(),),
    ) is not None


async def _markers(db):
    """Every ``schema_backfills`` marker carrying the mechanism's prefix."""
    rows = await db.fetchall("SELECT name FROM schema_backfills")
    return {row[0] for row in rows if row[0].startswith(EDGE_ORDER_NAME_PREFIX)}


def _own_function(db, role):
    """The name of the mechanism's own PostgreSQL function with ``role``."""
    (name,) = [
        obj.name for obj in edge_order_mechanism(db.backend_type)
        if obj.kind == "function" and obj.role == role
    ]
    return name


async def test_edges_written_while_the_triggers_were_wrong_are_derived_again(db):
    """A boot that has to restore the trigger set derives every edge again.

    There is one backfill marker, so a completed backfill is not repeated
    because a boot happened, or because another SQLite library opened the
    file. But a database whose triggers went missing, or gained a foreign one
    carrying the mechanism's name prefix, holds rows written while nothing
    derived them, or while something else did. The boot that restores the set
    clears the marker in the same transaction, and the backfill derives those
    rows again.
    """
    stamped = lambda value: json.dumps({"recorded_at": value})  # noqa: E731
    assert await _installed(db) == _wanted(db)
    assert await _marker_present(db)
    for obj in edge_order_mechanism(db.backend_type):
        if obj.kind == "trigger":
            await db.execute(db._drop_trigger_sql(obj.name, "graph_edges"))
    # With no trigger the column keeps whatever the writer put in it.
    await db.execute(
        "INSERT INTO graph_edges (source_id, target_id, label, properties, recorded_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("unmaintained", TARGET, LABEL, stamped("2026-05-01"), "forged"),
    )
    assert await _stamp(db, "unmaintained") == "forged"
    foreign = f"{EDGE_ORDER_NAME_PREFIX}foreign"
    if db.backend_type == "postgres":
        await db.execute(
            f"CREATE FUNCTION {foreign}() RETURNS trigger LANGUAGE plpgsql AS "
            "$s$ BEGIN NEW.recorded_at := 'stale'; RETURN NEW; END; $s$"
        )
        await db.execute(
            f"CREATE FUNCTION {EDGE_ORDER_NAME_PREFIX}extra(document text) "
            "RETURNS text LANGUAGE sql AS $s$ SELECT 'stale' $s$"
        )
        # An overload of the mechanism's own function name is foreign too.
        await db.execute(
            f"CREATE FUNCTION {_own_function(db, 'value')}(document jsonb) "
            "RETURNS text LANGUAGE sql AS $s$ SELECT 'stale' $s$"
        )
        assert await _overloads(db, _own_function(db, "value")) == 2
        await db.execute(
            f"CREATE TRIGGER {foreign} BEFORE INSERT OR UPDATE ON graph_edges "
            f"FOR EACH ROW EXECUTE FUNCTION {foreign}()"
        )
    else:
        await db.execute(
            f"CREATE TRIGGER {foreign} AFTER INSERT ON graph_edges FOR EACH ROW "
            "BEGIN UPDATE graph_edges SET recorded_at = 'stale' "
            "WHERE source_id = NEW.source_id AND target_id = NEW.target_id "
            "AND label = NEW.label; END"
        )
    await db.execute(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        ("under-foreign", TARGET, LABEL, stamped("2026-05-02")),
    )
    assert await _stamp(db, "under-foreign") == "stale"
    assert await _marker_present(db)

    await db.ensure_graph_edge_order()

    assert await _installed(db) == _wanted(db)
    if db.backend_type == "postgres":
        assert await _overloads(db, _own_function(db, "value")) == 1
        assert await _overloads(db, f"{EDGE_ORDER_NAME_PREFIX}extra") == 0
    assert await _marker_present(db)
    assert await _stamp(db, "unmaintained") == "2026-05-01"
    assert await _stamp(db, "under-foreign") == "2026-05-02"
    await db.execute(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        ("written-after", TARGET, LABEL, stamped("2026-05-03")),
    )
    assert await _stamp(db, "written-after") == "2026-05-03"


async def test_a_foreign_trigger_alone_changes_the_set_and_derives_again(db, monkeypatch):
    """The mechanism intact beside a foreign trigger is still a changed set.

    None of the mechanism's own objects is missing, but a trigger carrying its
    name prefix also wrote to the table. The boot retires it, clears the
    marker in the same transaction, and the backfill runs again.
    """
    foreign = f"{EDGE_ORDER_NAME_PREFIX}foreign"
    if db.backend_type == "postgres":
        await db.execute(
            f"CREATE FUNCTION {foreign}() RETURNS trigger LANGUAGE plpgsql AS "
            "$s$ BEGIN RETURN NEW; END; $s$"
        )
        await db.execute(
            f"CREATE TRIGGER {foreign} BEFORE INSERT ON graph_edges "
            f"FOR EACH ROW EXECUTE FUNCTION {foreign}()"
        )
    else:
        await db.execute(
            f"CREATE TRIGGER {foreign} AFTER INSERT ON graph_edges BEGIN SELECT 1; END"
        )
    triggers, _ = await _installed(db)
    assert triggers == _wanted(db)[0] | {foreign}
    assert await _marker_present(db)
    taken = []
    original_lock = AsyncDatabase.migration_lock

    @asynccontextmanager
    async def recording_lock(self, name):
        taken.append(name)
        async with original_lock(self, name):
            yield

    monkeypatch.setattr(AsyncDatabase, "migration_lock", recording_lock)
    await db.ensure_graph_edge_order()
    monkeypatch.setattr(AsyncDatabase, "migration_lock", original_lock)

    assert await _installed(db) == _wanted(db)
    assert edge_order_backfill_marker() in taken, taken
    assert await _marker_present(db)


async def test_a_foreign_marker_alone_is_retired_and_nothing_walked_again(db, monkeypatch):
    """A marker carrying the prefix that is not this version's is retired.

    One a walker of another version wrote after this version installed is
    the case: the boot retires it in the mechanism's transaction. The trigger
    set did not change, so this version's marker stays and no edge is walked
    again.
    """
    marker = edge_order_backfill_marker()
    await db.execute(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        ("e01", TARGET, LABEL, json.dumps({"recorded_at": "2026-07-01"})),
    )
    stray = f"{EDGE_ORDER_NAME_PREFIX}v0_backfill"
    await db._mark_backfill_completed(stray)
    assert await _markers(db) == {marker, stray}
    taken = []
    original_lock = AsyncDatabase.migration_lock

    @asynccontextmanager
    async def recording_lock(self, name):
        taken.append(name)
        async with original_lock(self, name):
            yield

    monkeypatch.setattr(AsyncDatabase, "migration_lock", recording_lock)
    await db.ensure_graph_edge_order()
    monkeypatch.setattr(AsyncDatabase, "migration_lock", original_lock)

    assert taken == [EDGE_ORDER_MECHANISM_LOCK]
    assert await _markers(db) == {marker}
    assert await _installed(db) == _wanted(db)


class _InjectedFailure(Exception):
    """Raised inside an install transaction, to show it is all or nothing."""


def _simulate_version_2(monkeypatch):
    """Make this build render a version 2 whose rule differs from version 1's.

    Version 2's stamp is version 1's with ``v2:`` in front, so each edge's
    value shows which version's rule derived it. Its names and marker come
    from the module's own naming, read after the version is bumped.
    """
    rule = graph_edge_order._string_stamp_sql

    def version_2_rule(backend_type, document):
        return f"('v2:' || ({rule(backend_type, document)}))"

    monkeypatch.setattr(graph_edge_order, "EDGE_ORDER_VERSION", 2)
    monkeypatch.setattr(graph_edge_order, "_string_stamp_sql", version_2_rule)


def _version_2(stamp):
    return None if stamp is None else f"v2:{stamp}"


#: Existing edges for the version tests: stamped ones, and unstamped ones
#: whose value is NULL under every version.
VERSIONED_EDGES = [
    (f"e{n:02d}", json.dumps({"recorded_at": f"2026-07-{n:02d}"}) if n % 4 else json.dumps({"n": n}))
    for n in range(1, 11)
]
VERSION_1_STAMPS = {
    source: json.loads(properties).get("recorded_at") for source, properties in VERSIONED_EDGES
}


async def _stamps(db):
    return {
        row[0]: row[1]
        for row in await db.fetchall("SELECT source_id, recorded_at FROM graph_edges")
    }


async def _objects(db):
    """Every trigger, function and marker carrying the mechanism's prefix."""
    triggers, functions = await _installed(db)
    return triggers, functions, await _markers(db)


def _version_objects(db, *, marked=True):
    """What :func:`_objects` reports with exactly the current version installed."""
    triggers, functions = _wanted(db)
    return triggers, functions, {edge_order_backfill_marker()} if marked else set()


async def test_a_new_version_replaces_the_old_in_one_transaction(db, monkeypatch):
    """rv-4283-4: version 2's install retires version 1 in the same transaction.

    A failure at the install's last statement leaves version 1 exactly as it
    was: nothing of version 2 exists and nothing of version 1 is gone. The
    install that commits leaves version 2's objects and marker alone, so
    version 1's triggers cannot fire beside version 2's, and version 2's walk
    derives every existing edge under its own rule. An edge written or
    updated afterwards gets version 2's value.
    """
    await db.execute_many(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        [(source, TARGET, LABEL, properties) for source, properties in VERSIONED_EDGES],
    )
    version_1 = _version_objects(db)
    assert await _objects(db) == version_1
    assert await _stamps(db) == VERSION_1_STAMPS

    _simulate_version_2(monkeypatch)
    version_2 = _version_objects(db)
    assert not (version_1[0] | version_1[2]) & (version_2[0] | version_2[2])
    original_execute = db._backend.execute
    seen_inside = []

    async def fail_at_marker_retirement(sql, *args, **kwargs):
        if sql.startswith("DELETE FROM schema_backfills"):
            # Read on the install's own connection, inside its transaction:
            # version 2 exists and version 1's triggers and functions are gone.
            seen_inside.append(await _installed(db))
            raise _InjectedFailure(sql)
        return await original_execute(sql, *args, **kwargs)

    monkeypatch.setattr(db._backend, "execute", fail_at_marker_retirement)
    # The install's transaction reports the failure as its own.
    with pytest.raises(TransactionError) as raised:
        await db.ensure_graph_edge_order()
    monkeypatch.setattr(db._backend, "execute", original_execute)
    assert isinstance(raised.value.__cause__, _InjectedFailure), raised.value
    assert seen_inside == [_wanted(db)]
    # One failure undid all of it: the install was one transaction.
    assert await _objects(db) == version_1
    assert await _stamps(db) == VERSION_1_STAMPS

    await db.ensure_graph_edge_order()
    assert await _objects(db) == version_2
    assert await _stamps(db) == {
        source: _version_2(stamp) for source, stamp in VERSION_1_STAMPS.items()
    }
    await db.execute(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        ("after", TARGET, LABEL, json.dumps({"recorded_at": "2026-09-01"})),
    )
    await db.execute(
        "UPDATE graph_edges SET properties = ? WHERE source_id = ?",
        (json.dumps({"recorded_at": "2026-09-02"}), "e01"),
    )
    assert await _stamp(db, "after") == "v2:2026-09-01"
    assert await _stamp(db, "e01") == "v2:2026-09-02"


@pytest.fixture
async def postgres_location(tmp_path):
    async with _location("postgres", tmp_path) as where:
        yield where


async def _lock_waiters(probe):
    """How many sessions wait for a lock on this case's ``graph_edges``.

    ``'graph_edges'::regclass`` resolves through the probe's search path, the
    case's own schema, and the database is this one, so no other case's
    table is counted.
    """
    row = await probe.fetchone(
        "SELECT count(*) FROM pg_locks WHERE NOT granted "
        "AND relation = 'graph_edges'::regclass "
        "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
    )
    return row[0]


async def _settle(*tasks):
    """Cancel what is still running and wait for every task to end.

    For a failing case: a task held in a transaction or a walk would
    otherwise outlive it, holding locks its schema's teardown waits for.
    Outcomes are collected, never raised; the case's own assertion is the
    failure.
    """
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.native_postgres
async def test_a_version_install_never_deadlocks_a_reader_that_then_writes(
    postgres_location, monkeypatch
):
    """PostgreSQL: the install takes the table's strongest lock first.

    A transaction that read ``graph_edges`` holds ``ACCESS SHARE`` on it.
    Version 2's install creates its trigger (``SHARE ROW EXCLUSIVE``) and
    drops version 1's (``ACCESS EXCLUSIVE``). Had it created first, it would
    hold the one lock while waiting on the reader for the other, and the
    reader's write would then wait on it: a deadlock, which PostgreSQL ends
    by aborting one of them. Locking the table first, the install holds
    nothing the reader waits for, so the reader's write goes ahead of it,
    commits, and the install then completes.
    """
    db = await postgres_location.open()
    await db.execute_many(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        [(source, TARGET, LABEL, properties) for source, properties in VERSIONED_EDGES],
    )
    reader = await postgres_location.open(schema_initializer=_no_schema)
    probe = await postgres_location.open(schema_initializer=_no_schema)
    has_read, write = asyncio.Event(), asyncio.Event()

    async def read_then_write():
        async with reader.transaction():
            await reader.fetchall("SELECT source_id FROM graph_edges")
            has_read.set()
            await write.wait()
            await reader.execute(
                "UPDATE graph_edges SET properties = ? WHERE source_id = ?",
                (json.dumps({"recorded_at": "2026-09-03"}), "e01"),
            )

    reading = asyncio.create_task(read_then_write())
    installing = None
    try:
        await asyncio.wait_for(has_read.wait(), timeout=30)
        _simulate_version_2(monkeypatch)
        installing = asyncio.create_task(db.ensure_graph_edge_order())
        for _ in range(600):
            if await _lock_waiters(probe):
                break
            await asyncio.sleep(0.05)
        # The install waits for the reader, which still holds its read lock.
        assert await _lock_waiters(probe) == 1
        write.set()
        await asyncio.wait_for(reading, timeout=30)
        await asyncio.wait_for(installing, timeout=30)
    finally:
        write.set()
        await _settle(*(task for task in (reading, installing) if task is not None))

    assert await _objects(db) == _version_objects(db)
    # The reader's write committed under version 1's trigger; version 2's
    # walk then derived it again.
    assert await _stamp(db, "e01") == "v2:2026-09-03"


class _Hold:
    """Holds one database's backfill walk before its ``at``-th batch."""

    def __init__(self, at: int) -> None:
        self.at = at
        self.batches = 0
        self.reached = asyncio.Event()
        self.release = asyncio.Event()


async def test_an_older_walker_finishing_after_a_new_install_does_not_mark_it_done(
    location, monkeypatch
):
    """Nellie's race (PR #4350): version 1's walker finishes after version 2 installs.

    Version 1's boot walks the existing edges three at a time and is held
    before its second batch, its first batch derived under version 1's rule.
    Version 2 then installs and is held before its walk's first batch, which
    reads the marker again under its lock, as every batch does. Version 1's
    walker resumes and finishes. Had the versions shared a marker, it would
    mark the backfill done, version 2's first batch would find it and stop,
    and the edges of version 1's first batch would keep version 1's values for
    good.

    Version 1 can only mark version 1 done. On SQLite it finishes: its later
    writes are re-derived by version 2's triggers, and it marks version 1. On
    PostgreSQL its next batch calls version 1's value function, which version
    2's install dropped, and raises. Either way version 2's walk derives
    every edge, and the next boot retires a version 1 marker written after the
    install.
    """
    old = await location.open(schema_initializer=_pre_4283_schema)
    await old.execute_many(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        [(source, TARGET, LABEL, properties) for source, properties in VERSIONED_EDGES],
    )
    await old.close()
    monkeypatch.setattr(graph_edge_order, "EDGE_ORDER_BACKFILL_BATCH", 3)
    version_1_marker = edge_order_backfill_marker()
    first_batch = [source for source, _ in VERSIONED_EDGES[:3]]

    # Each database is held in its walk, told apart by the order in which
    # they first walk; the walk's lock is the marker, whatever it is named.
    holds = [_Hold(at=2), _Hold(at=1)]
    version_1_hold, version_2_hold = holds
    walking = {}
    original_lock = AsyncDatabase.migration_lock

    @asynccontextmanager
    async def holding_lock(self, name):
        if name.startswith(EDGE_ORDER_NAME_PREFIX) and name != EDGE_ORDER_MECHANISM_LOCK:
            hold = walking.get(id(self))
            if hold is None:
                hold = walking[id(self)] = holds.pop(0)
            hold.batches += 1
            if hold.batches == hold.at:
                hold.reached.set()
                await hold.release.wait()
        async with original_lock(self, name):
            yield

    monkeypatch.setattr(AsyncDatabase, "migration_lock", holding_lock)
    tasks = [asyncio.create_task(location.open())]
    version_1 = tasks[0]
    try:
        await asyncio.wait_for(version_1_hold.reached.wait(), timeout=60)
        probe = await location.open(schema_initializer=_no_schema)
        held_at = await _stamps(probe)
        assert {source: held_at[source] for source in first_batch} == {
            source: VERSION_1_STAMPS[source] for source in first_batch
        }
        assert all(held_at[source] is None for source, _ in VERSIONED_EDGES[3:])

        _simulate_version_2(monkeypatch)
        tasks.append(asyncio.create_task(location.open()))
        version_2 = tasks[1]
        await asyncio.wait_for(version_2_hold.reached.wait(), timeout=60)
        assert await _objects(probe) == _version_objects(probe, marked=False)

        version_1_hold.release.set()
        if location.backend == "sqlite":
            await asyncio.wait_for(version_1, timeout=60)
            assert await _markers(probe) == {version_1_marker}
        else:
            with pytest.raises(TransactionError, match="does not exist") as raised:
                await asyncio.wait_for(version_1, timeout=60)
            assert isinstance(raised.value.__cause__, QueryError), raised.value
            assert await _markers(probe) == set()
        # Only version 2's walk can still correct version 1's first batch.
        finished_at = await _stamps(probe)
        assert {source: finished_at[source] for source in first_batch} == {
            source: VERSION_1_STAMPS[source] for source in first_batch
        }

        version_2_hold.release.set()
        db = await asyncio.wait_for(version_2, timeout=60)
    finally:
        version_1_hold.release.set()
        version_2_hold.release.set()
        await _settle(*tasks)
    monkeypatch.setattr(AsyncDatabase, "migration_lock", original_lock)
    assert await _stamps(db) == {
        source: _version_2(stamp) for source, stamp in VERSION_1_STAMPS.items()
    }
    assert await _marker_present(db)
    await db.ensure_graph_edge_order()
    assert await _objects(db) == _version_objects(db)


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
#: return them, including every document a backend refuses that Python reads.
#: A stamp derived again in Python disagrees with the column on these: ``b``
#: to ``d``, ``h`` and ``i`` are unstamped on both backends while Python reads
#: a string stamp, and ``f``, ``g`` and ``j`` too on PostgreSQL.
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
    """The read's order over column values: newest first by code point, unstamped last.

    Python compares strings by code point, as the read does.
    """
    stamped = sorted((source for source, stamp in stamps.items() if stamp is not None))
    stamped.sort(key=lambda source: stamps[source], reverse=True)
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
    # The documents a backend refuses are where a stamp read again in Python
    # would diverge from the column.
    if db.backend_type == "postgres":
        assert all(stamps[source] is None for source in "bcdfghij"), stamps
    else:
        assert all(stamps[source] is None for source in "bcdhi"), stamps
        documents = dict(PAGED_DOCUMENTS)
        for source, allowed in (("f", ("a\x00b", "a")), ("g", ("a\x00a", "a"))):
            assert stamps[source] == await _library_reads(db, documents[source], allowed)
        assert stamps["j"] == "2024-01-01", stamps
    expected = _column_order(stamps)

    whole = await graph.query_in_edges(
        TARGET, LABEL, order_property=EDGE_ORDER_PROPERTY, limit=100
    )
    assert [edge.source_id for edge in whole] == expected
    assert {edge.source_id: edge.stamp for edge in whole} == stamps
    for limit in (1, 2, 3):
        seen = await _every_page(graph, limit, len(PAGED_DOCUMENTS))
        assert [edge.source_id for edge in seen] == expected, limit


async def test_one_page_never_returns_an_edge_twice(db, monkeypatch):
    """A page that crosses into the unstamped edges reads them in a second statement.

    An edge the first statement returned as stamped can lose its stamp before
    the second runs. It is then among the unstamped edges the second reads,
    and is dropped there: the page holds each edge once and is still full.
    """
    await db.execute_many(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        [
            ("a", TARGET, LABEL, json.dumps({"recorded_at": "2026-01-02"})),
            ("b", TARGET, LABEL, json.dumps({"recorded_at": "2026-01-01"})),
            ("c", TARGET, LABEL, json.dumps({"other": 1})),
            ("d", TARGET, LABEL, json.dumps({"other": 2})),
        ],
    )
    graph = AsyncGraphStore(db)
    original = graph._in_edge_range
    statements = []

    async def unstamp_b_between_statements(*args, **kwargs):
        edges = await original(*args, **kwargs)
        statements.append([edge.source_id for edge in edges])
        if len(statements) == 1:
            await db.execute(
                "UPDATE graph_edges SET properties = ? "
                "WHERE source_id = ? AND target_id = ? AND label = ?",
                (json.dumps({"other": 0}), "b", TARGET, LABEL),
            )
        return edges

    monkeypatch.setattr(graph, "_in_edge_range", unstamp_b_between_statements)
    page = await graph.query_in_edges(
        TARGET, LABEL, order_property=EDGE_ORDER_PROPERTY, limit=3,
        after=EdgePagePosition(stamp="2026-01-02", source_id="a"),
    )
    assert statements == [["b"], ["b", "c", "d"]]
    assert [edge.source_id for edge in page] == ["b", "c", "d"]
    assert page[0].stamp == "2026-01-01"


#: ``(name, properties, unstamped on SQLite, unstamped on PostgreSQL)``.
#: Every document carries a string stamp newer than any accepted edge's, and
#: is written by the graph store, so it is the text ``json.dumps`` makes of
#: it: ``NaN`` and ``Infinity`` for a float that is not finite, ``\u0000`` and
#: ``\ud800`` escapes for a NUL and a lone surrogate. PostgreSQL refuses every
#: one of these documents. SQLite refuses the first three, accepts the NUL and
#: the surrogate in ``resolved_from``, and gives no value to a stamp that
#: itself holds a lone surrogate.
REFUSED_DOCUMENTS = [
    ("nan", {"recorded_at": "2026-02-01", "score": float("nan")}, True, True),
    ("inf", {"recorded_at": "2026-02-01", "score": float("inf")}, True, True),
    ("ninf", {"recorded_at": "2026-02-01", "score": float("-inf")}, True, True),
    ("nul", {"recorded_at": "2026-02-01", "resolved_from": "Al\x00ice"}, False, True),
    ("surrogate", {"recorded_at": "2026-02-01", "resolved_from": "Al\ud800ice"}, False, True),
    ("stamp-surrogate", {"recorded_at": "2026-02-01\ud800"}, True, True),
]

#: Edges both backends accept: two stamped, one not.
ACCEPTED_DOCUMENTS = [
    ("new", {"recorded_at": "2026-01-02"}),
    ("old", {"recorded_at": "2026-01-01"}),
    ("plain", {"resolved_from": "Alice"}),
]


async def test_a_refused_document_orders_as_unstamped(db):
    """rv-4283-3: a document the backend refuses orders as unstamped there.

    Each edge is written through the graph store, then written again through
    its conflict branch; no write raises. The read returns every edge with its
    properties, and no read raises. An edge whose document the backend
    refuses has no stamp, so it orders among the unstamped edges by source
    whatever its ``recorded_at`` says, and every page at limits 1, 2 and 3
    reads each edge once. On PostgreSQL that includes a NUL and a lone
    surrogate in ``resolved_from``, a free-text concept label; SQLite accepts
    both and stamps them. A stamp holding a lone surrogate has no value on
    either backend.
    """
    graph = AsyncGraphStore(db, agent_id=AGENT)
    await _owned_node(graph, TARGET)
    documents = [(name, props) for name, props, *_ in REFUSED_DOCUMENTS] + ACCEPTED_DOCUMENTS
    source = {name: f"src:{AGENT}:{name}" for name, _ in documents}
    for name, properties in documents:
        await _owned_node(graph, source[name])
        await graph.add_edge(source[name], TARGET, LABEL, properties=properties)
        await graph.add_edge(source[name], TARGET, LABEL, properties=properties)

    postgres = db.backend_type == "postgres"
    without_stamp = {
        name for name, _, on_sqlite, on_postgres in REFUSED_DOCUMENTS
        if (on_postgres if postgres else on_sqlite)
    }
    assert without_stamp == (
        {"nan", "inf", "ninf", "nul", "surrogate", "stamp-surrogate"}
        if postgres else {"nan", "inf", "ninf", "stamp-surrogate"}
    )
    want = {
        name: None if name in without_stamp else properties.get(EDGE_ORDER_PROPERTY)
        for name, properties in documents
    }
    assert {name: await _stamp(db, source[name]) for name, _ in documents} == want
    stamped = ["nul", "surrogate", "new", "old"] if not postgres else ["new", "old"]
    unstamped = sorted(name for name, stamp in want.items() if stamp is None)
    expected = [source[name] for name in stamped + unstamped]

    whole = await graph.query_in_edges(
        TARGET, LABEL, order_property=EDGE_ORDER_PROPERTY, limit=100
    )
    assert [edge.source_id for edge in whole] == expected
    by_source = {edge.source_id: edge for edge in whole}
    for name, properties in documents:
        edge = by_source[source[name]]
        assert edge.stamp == want[name], name
        # As JSON text, since NaN is unequal to itself.
        assert json.dumps(edge.properties, sort_keys=True) == json.dumps(
            properties, sort_keys=True
        ), name
    for limit in (1, 2, 3):
        seen = await _every_page(graph, limit, len(expected))
        assert [edge.source_id for edge in seen] == expected, limit


#: A stamped object 1001 levels deep, counting the outer object: one past the
#: limit of SQLite's ``json_valid`` from 3.45.1, inside PostgreSQL's.
_NESTED_1001 = '{"recorded_at": "2026-03-01", "d": ' + "[" * 1000 + "]" * 1000 + "}"


@dataclass(frozen=True)
class _Divergent:
    """A class of document one backend refuses and the other accepts.

    ``refused_by`` names the backend whose JSON reader refuses it; for the
    nesting depth that is SQLite's ``json_valid`` from 3.45.1, which this
    library is asked (``STORAGE_ARCHITECTURE.md``).
    """

    properties: str
    refused_by: str


#: The four classes rv-4283-4 names. Each carries a stamp newer than any
#: accepted edge's, so where it is refused its edge moves from first to among
#: the unstamped edges.
DIVERGENT_CLASSES = {
    "escaped-nul": _Divergent(
        '{"recorded_at": "2026-03-01", "resolved_from": "Al\\u0000ice"}', "postgres"
    ),
    "surrogate-elsewhere": _Divergent(
        '{"recorded_at": "2026-03-01", "resolved_from": "Al\\ud800ice"}', "postgres"
    ),
    "huge-number": _Divergent('{"recorded_at": "2026-03-01", "n": 1e999999}', "postgres"),
    "nesting-depth": _Divergent(_NESTED_1001, "sqlite"),
}


async def _sqlite_refuses_by_depth(db, properties):
    """Whether this SQLite library's ``json_valid`` refuses ``properties``.

    Measured: 3.45.1 and later refuse 1001 levels, 3.40.0 and earlier accept
    up to 2000; 3.41 to 3.44 were not measured, so there the library is
    asked and either answer is accepted.
    """
    version = tuple(
        int(part)
        for part in (await db.fetchone("SELECT sqlite_version()"))[0].split(".")[:3]
    )
    refused = not (await db.fetchone("SELECT json_valid(?)", (properties,)))[0]
    if version >= (3, 45, 1):
        assert refused, version
    elif version <= (3, 40, 0):
        assert not refused, version
    return refused


@pytest.mark.parametrize(
    "name",
    [
        "escaped-nul",
        "surrogate-elsewhere",
        "huge-number",
        # The read decodes each edge's properties with Python's json, which
        # raises past the interpreter's recursion limit on Python 3.11, as it
        # did before #4283 (STORAGE_ARCHITECTURE.md); 3.12 and later read it.
        pytest.param(
            "nesting-depth",
            marks=pytest.mark.skipif(
                sys.version_info < (3, 12),
                reason="Python 3.11's json cannot read 1001 levels",
            ),
        ),
    ],
)
async def test_a_class_one_backend_refuses_orders_as_unstamped_there(db, name):
    """rv-4283-4: each class of document only one backend refuses, on both backends.

    The document is written by a raw INSERT and by a raw UPDATE of an edge
    that was stamped; no write raises. On the backend that refuses it, both
    edges have no stamp and order among the unstamped edges by source; on
    the other, both carry the document's stamp and order first. The read
    returns every edge with its properties, at limits 1, 2, 3 and 100, each
    once, and no read raises.
    """
    case = DIVERGENT_CLASSES[name]
    rows = [
        ("divergent-inserted", case.properties),
        ("divergent-updated", json.dumps({"recorded_at": "2026-01-03"})),
        ("new", json.dumps({"recorded_at": "2026-01-02"})),
        ("old", json.dumps({"recorded_at": "2026-01-01"})),
        ("plain", json.dumps({"resolved_from": "Alice"})),
    ]
    await db.execute_many(
        "INSERT INTO graph_edges (source_id, target_id, label, properties) VALUES (?, ?, ?, ?)",
        [(source, TARGET, LABEL, properties) for source, properties in rows],
    )
    await db.execute(
        "UPDATE graph_edges SET properties = ? WHERE source_id = ?",
        (case.properties, "divergent-updated"),
    )
    if db.backend_type == "sqlite" and case.refused_by == "sqlite":
        refused = await _sqlite_refuses_by_depth(db, case.properties)
    else:
        refused = db.backend_type == case.refused_by
    divergent = {"divergent-inserted", "divergent-updated"}
    want = {
        "divergent-inserted": None if refused else "2026-03-01",
        "divergent-updated": None if refused else "2026-03-01",
        "new": "2026-01-02",
        "old": "2026-01-01",
        "plain": None,
    }
    assert {source: await _stamp(db, source) for source in want} == want
    expected = (
        ["new", "old", "divergent-inserted", "divergent-updated", "plain"]
        if refused
        else ["divergent-inserted", "divergent-updated", "new", "old", "plain"]
    )
    assert _column_order(want) == expected

    graph = AsyncGraphStore(db)
    whole = await graph.query_in_edges(
        TARGET, LABEL, order_property=EDGE_ORDER_PROPERTY, limit=100
    )
    assert [edge.source_id for edge in whole] == expected
    for edge in whole:
        assert edge.stamp == want[edge.source_id], edge.source_id
        document = case.properties if edge.source_id in divergent else dict(rows)[edge.source_id]
        # As JSON text: 1e999999 reads as infinity, which json writes back.
        assert json.dumps(edge.properties) == json.dumps(json.loads(document)), edge.source_id
    for limit in (1, 2, 3):
        seen = await _every_page(graph, limit, len(expected))
        assert [edge.source_id for edge in seen] == expected, limit


async def test_a_generic_reader_reads_every_column_of_every_edge(db):
    """The column holds only text a reader decodes, as ``properties`` is.

    The Database Explorer reads ``graph_edges`` with ``SELECT *``. SQLite
    decodes an escaped lone surrogate to three bytes that are not UTF-8, so a
    stamp holding one would be a column Python's driver cannot read as text,
    on an edge whose ``properties`` it reads, and every explorer page holding
    the edge would fail (an HTTP 500). The stamp has no value instead, as on
    PostgreSQL. ``SELECT *`` runs on both backends; the explorer itself on
    SQLite, since on PostgreSQL it reads the public schema only.
    """
    graph = AsyncGraphStore(db, agent_id=AGENT)
    await _owned_node(graph, TARGET)
    documents = {
        "stamp-surrogate": {"recorded_at": "2026-02-01\ud800"},
        "lone-low": {"recorded_at": "\udc00"},
        "other-surrogate": {"recorded_at": "2026-02-02", "resolved_from": "Al\ud800ice"},
        "pair": {"recorded_at": "2026-02-03\U0001F600"},
        "plain": {"recorded_at": "2026-02-04"},
    }
    want = {
        "stamp-surrogate": None,
        "lone-low": None,
        # PostgreSQL refuses the whole document; SQLite reads the stamp.
        "other-surrogate": None if db.backend_type == "postgres" else "2026-02-02",
        "pair": "2026-02-03\U0001F600",
        "plain": "2026-02-04",
    }
    source = {name: f"src:{AGENT}:{name}" for name in documents}
    for name, properties in documents.items():
        await _owned_node(graph, source[name])
        await graph.add_edge(source[name], TARGET, LABEL, properties=properties)

    if db.backend_type == "sqlite":
        columns = [row[1] for row in await db.fetchall("PRAGMA table_info(graph_edges)")]
    else:
        columns = [row[0] for row in await db.fetchall(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = 'graph_edges' "
            "ORDER BY ordinal_position"
        )]
    rows = await db.fetchall("SELECT * FROM graph_edges")
    by_source = {row[columns.index("source_id")]: row for row in rows}
    assert {
        name: by_source[source[name]][columns.index("recorded_at")] for name in documents
    } == want
    if db.backend_type != "sqlite":
        # The explorer reads PostgreSQL's public schema only, and this case
        # runs in a schema of its own.
        return

    storage = SimpleNamespace(db=db, agent_id=AGENT, privacy_config=None)
    request = SimpleNamespace(
        state=SimpleNamespace(agent=SimpleNamespace(storage=storage, agent_id=AGENT))
    )
    page = await query_database_table(
        request, "graph_edges", limit=50, offset=0, search=None
    )
    explored = {row["source_id"]: row for row in page["rows"]}
    assert {name: explored[source[name]]["recorded_at"] for name in documents} == want
    for name, properties in documents.items():
        assert json.loads(explored[source[name]]["properties"]) == properties, name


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
        if db.backend_type == "postgres":
            rows = await db.fetchall("EXPLAIN " + sql, params)
            plan = "\n".join(str(row[0]) for row in rows)
            assert f"Scan using {EDGE_ORDER_INDEX}_" in plan, plan
            assert "Sort" not in plan, plan
        else:
            rows = await db.fetchall("EXPLAIN QUERY PLAN " + sql, params)
            plan = "\n".join(str(row[-1]) for row in rows)
            # SQLite before 3.36.0 prints "SEARCH TABLE graph_edges".
            assert re.search(
                rf"SEARCH (TABLE )?graph_edges USING (COVERING )?INDEX {EDGE_ORDER_INDEX}_",
                plan,
            ), plan
            assert "TEMP B-TREE" not in plan, plan
        order = sql.split("ORDER BY", 1)[1]
        assert "properties" not in order and "recorded_at" in order, sql
