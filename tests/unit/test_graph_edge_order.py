"""The edge order mechanism's pure parts: its SQLite dialect and stamp transport (#4283).

``graph_edges.recorded_at`` is derived by the backend's own JSON reader, which
on SQLite reads JSON5 from 3.42.0. The trigger asks that reader whether it
parses a document before asking it for the value, and the question has to be
put with a function the library has. The database-backed behaviour is in
``tests/integration/test_graph_edge_order_backends.py``.
"""

from __future__ import annotations

import sqlite3

import pytest

from kestrel_sovereign.storage.graph_edge_order import (
    EdgeOrderDialect,
    edge_order_backfill_marker,
    edge_order_derived_sql,
    edge_order_fingerprint,
    edge_order_mechanism,
    edge_order_stamp_from_column,
    edge_order_stamp_placeholder,
    edge_order_stamp_select,
    edge_order_stamp_value,
)


@pytest.mark.parametrize(
    "version, reads_json5",
    [("3.37.2", False), ("3.41.2", False), ("3.42.0", True), ("3.50.4", True), ("3.53.1", True)],
)
def test_a_sqlite_dialect_reads_json5_from_3_42_0(version, reads_json5):
    dialect = EdgeOrderDialect.sqlite(version)
    assert dialect.sqlite_version == tuple(int(part) for part in version.split("."))
    assert dialect.reads_json5 is reads_json5


def test_the_guard_is_a_function_the_library_has():
    """``json_error_position`` from 3.42.0, ``json_valid`` before it, never both."""
    before = edge_order_derived_sql(EdgeOrderDialect.sqlite("3.41.2"), "properties")
    since = edge_order_derived_sql(EdgeOrderDialect.sqlite("3.42.0"), "properties")
    assert "json_valid(properties)" in before and "json_error_position" not in before
    assert "json_error_position(properties) = 0" in since and "json_valid" not in since
    for dialect in (EdgeOrderDialect.sqlite("3.41.2"), EdgeOrderDialect.sqlite("3.42.0")):
        derived = edge_order_derived_sql(dialect, "NEW.properties")
        for obj in edge_order_mechanism(dialect):
            assert derived in obj.ddl, obj.name


def test_the_fingerprint_follows_the_ddl_not_the_version():
    """A library across 3.42.0 is a different mechanism; one on the same side is not."""
    old, new, newer = (
        EdgeOrderDialect.sqlite(version) for version in ("3.41.2", "3.42.0", "3.50.4")
    )
    assert edge_order_fingerprint(new) == edge_order_fingerprint(newer)
    assert edge_order_fingerprint(old) != edge_order_fingerprint(new)
    assert edge_order_backfill_marker(old) != edge_order_backfill_marker(new)
    assert {obj.name for obj in edge_order_mechanism(old)}.isdisjoint(
        obj.name for obj in edge_order_mechanism(new)
    )
    assert edge_order_fingerprint(EdgeOrderDialect("postgres")) not in {
        edge_order_fingerprint(old), edge_order_fingerprint(new)
    }


@pytest.mark.parametrize(
    "backend, version",
    [
        ("postgres", (3, 42, 0)),
        ("sqlite", None),
        ("sqlite", (3, 42)),
        ("sqlite", (3, 42, True)),
        ("sqlite", "3.42.0"),
        ("mysql", None),
    ],
)
def test_a_dialect_refuses_what_it_cannot_render(backend, version):
    with pytest.raises(ValueError):
        EdgeOrderDialect(backend, version)


@pytest.mark.parametrize("version", ["", "3", "3.42", "3.x.0", "three"])
def test_a_sqlite_version_that_is_not_one_is_refused(version):
    with pytest.raises(ValueError, match="not a SQLite version"):
        EdgeOrderDialect.sqlite(version)


#: Documents on which the readers of the SQLite releases this host runs
#: disagree with one-argument ``json_valid``, or raise.
_DOCUMENTS = [
    '{"recorded_at": "2026"}',
    '{"recorded_at": "2026", "s": NaN}',
    '{"recorded_at": "2026", "s": -Infinity}',
    '{recorded_at: "2026"}',
    '{"recorded_at": "2026",}',
    "{'recorded_at': '2026'}",
    '{"recorded_at": "2026"} // a comment',
    '{"recorded_at": ',
    "",
    "[" * 1001 + "]" * 1001,
    "[1]",
    '"2026"',
    '{"recorded_at": 7}',
    '{"recorded_at": "a\\u0000b"}',
    None,
    b'{"recorded_at": "2026"}',
    b"\x00\x01",
]


def test_the_guard_holds_exactly_when_this_librarys_reader_parses():
    """C1 on SQLite, against the library the process runs.

    The derived value is what ``json_type`` / ``json_extract`` read where they
    parse the document, and NULL where they raise, and evaluating it never
    raises (C2).
    """
    connection = sqlite3.connect(":memory:")
    try:
        version = connection.execute("SELECT sqlite_version()").fetchone()[0]
        derived = edge_order_derived_sql(EdgeOrderDialect.sqlite(version), "?")
        for document in _DOCUMENTS:
            parameters = (document,) * derived.count("?")
            value = connection.execute(f"SELECT {derived}", parameters).fetchone()[0]
            try:
                kind, text = connection.execute(
                    "SELECT json_type(?, '$.recorded_at'), json_extract(?, '$.recorded_at')",
                    (document, document),
                ).fetchone()
            except sqlite3.OperationalError:
                assert value is None, document
                continue
            assert value == (text if kind == "text" else None), document
    finally:
        connection.close()


def test_sqlite_carries_a_stamp_as_its_bytes():
    """A lone surrogate and an embedded NUL survive the round trip exactly."""
    for stamp in ("2026-07-01T00:00:00+00:00", "a\x00b", "\ud800", "\udfff\ud800", "café"):
        bound = edge_order_stamp_value("sqlite", stamp)
        assert isinstance(bound, bytes)
        assert edge_order_stamp_from_column("sqlite", bound) == stamp
    assert edge_order_stamp_from_column("sqlite", None) is None
    assert edge_order_stamp_select("sqlite") == "CAST(recorded_at AS BLOB)"
    assert edge_order_stamp_placeholder("sqlite") == "CAST(? AS TEXT)"


def test_postgres_carries_a_stamp_as_text():
    assert edge_order_stamp_value("postgres", "2026") == "2026"
    assert edge_order_stamp_from_column("postgres", "2026") == "2026"
    assert edge_order_stamp_from_column("postgres", None) is None
    assert edge_order_stamp_select("postgres") == "recorded_at"
    assert edge_order_stamp_placeholder("postgres") == "?"
