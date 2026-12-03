"""The edge order mechanism's pure parts: its one rule, rendered (#4283).

``graph_edges.recorded_at`` is derived by triggers whose SQLite rule is
rendered the same whatever the library: one-argument ``json_valid`` decides
whether a document is read at all (rv-4283-3), and a stamp holding an encoded
surrogate has no value. The database-backed behaviour is in
``tests/integration/test_graph_edge_order_backends.py``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import sqlite3

import pytest

from kestrel_sovereign.storage import graph_edge_order
from kestrel_sovereign.storage.graph_edge_order import (
    EDGE_ORDER_NAME_PREFIX,
    EDGE_ORDER_VERSION,
    _holds_encoded_surrogate_sql,
    edge_order_backfill_marker,
    edge_order_derived_sql,
    edge_order_mechanism,
)

_BACKENDS = ("sqlite", "postgres")


def test_the_mechanism_is_named_by_version_and_role_alone():
    """Version 1's exact names: prefix, version, role, and nothing else.

    No library version or boot-time fingerprint reaches a name or the marker,
    so a database file opened by one SQLite library and then another finds
    the objects and the marker it expects (P3 of the #4283 self-review). The
    version is a constant of the build (rv-4283-4).
    """
    assert EDGE_ORDER_VERSION == 1
    assert [(o.kind, o.name) for o in edge_order_mechanism("sqlite")] == [
        ("trigger", "graph_edges_recorded_at_v1_insert"),
        ("trigger", "graph_edges_recorded_at_v1_update"),
    ]
    assert [(o.kind, o.name) for o in edge_order_mechanism("postgres")] == [
        ("function", "graph_edges_recorded_at_v1_value"),
        ("function", "graph_edges_recorded_at_v1_stamp"),
        ("trigger", "graph_edges_recorded_at_v1_stamp"),
    ]
    assert edge_order_backfill_marker() == "graph_edges_recorded_at_v1_backfill"
    assert list(inspect.signature(edge_order_mechanism).parameters) == ["backend_type"]
    assert list(inspect.signature(edge_order_derived_sql).parameters) == [
        "backend_type", "document",
    ]
    assert list(inspect.signature(edge_order_backfill_marker).parameters) == []


@pytest.mark.parametrize("backend", _BACKENDS)
def test_every_name_and_the_marker_follow_the_version(backend, monkeypatch):
    """A bumped version renames every object and the marker, and nothing else.

    Read when each name is made, so a later version's objects and marker can
    never be mistaken for this one's, and a walker of one version can only
    mark its own version done (rv-4283-4).
    """
    def names():
        return [o.name for o in edge_order_mechanism(backend)] + [
            edge_order_backfill_marker()
        ]

    current = names()
    assert all(name.startswith(f"{EDGE_ORDER_NAME_PREFIX}v1_") for name in current)
    monkeypatch.setattr(graph_edge_order, "EDGE_ORDER_VERSION", 2)
    bumped = names()
    assert bumped == [
        name.replace(f"{EDGE_ORDER_NAME_PREFIX}v1_", f"{EDGE_ORDER_NAME_PREFIX}v2_", 1)
        for name in current
    ]
    assert not set(bumped) & set(current)


def _rendering(backend: str) -> str:
    """Everything the mechanism renders for ``backend``, in one text.

    Each object's kind, role, name, arguments and DDL; the backfill's value
    SQL; and the marker.
    """
    lines = [
        f"marker {edge_order_backfill_marker()}",
        f"backfill {edge_order_derived_sql(backend, 'properties')}",
    ]
    for obj in edge_order_mechanism(backend):
        lines.append(f"{obj.kind} {obj.role} {obj.name}({obj.arguments}) {obj.ddl}")
    return "\n".join(lines)


#: The SHA-256 of :func:`_rendering`, by ``EDGE_ORDER_VERSION`` and backend.
#: Boot compares objects by name alone, so a change to what is rendered must
#: come with a new version, or a database that already runs the old DDL would
#: keep it. When the rendering changes: bump ``EDGE_ORDER_VERSION`` and append
#: that version's entry. Never edit an existing entry: a database somewhere
#: runs exactly that version's DDL.
RENDERED_SHA256 = {
    1: {
        "sqlite": "a641724b09f3481ddc0b5f08c7c893ce89cb70623d04faa085307bf1b7126dc8",
        "postgres": "d184173ac1fc1598132fdefd5d557b73d85396dd836a392e461f466c3fb181d9",
    },
}


def test_every_version_up_to_the_current_one_is_pinned():
    """The pins are the versions' history: one entry per version, none skipped."""
    assert sorted(RENDERED_SHA256) == list(range(1, EDGE_ORDER_VERSION + 1)), (
        f"EDGE_ORDER_VERSION is {EDGE_ORDER_VERSION}: pin every version up to it, "
        "appending the new version's entry"
    )
    assert all(set(pins) == set(_BACKENDS) for pins in RENDERED_SHA256.values())


@pytest.mark.parametrize("backend", _BACKENDS)
def test_the_rendered_ddl_is_pinned_to_its_version(backend):
    """A change to the rendered DDL without a new version fails here (rv-4283-4)."""
    digest = hashlib.sha256(_rendering(backend).encode("utf-8")).hexdigest()
    pinned = RENDERED_SHA256.get(EDGE_ORDER_VERSION, {}).get(backend)
    assert digest == pinned, (
        f"the {backend} rendering of edge order version {EDGE_ORDER_VERSION} "
        f"hashes to {digest}, but that version is pinned to {pinned}. A changed "
        "rule or DDL needs a new version: bump EDGE_ORDER_VERSION in "
        "kestrel_sovereign/storage/graph_edge_order.py and append its entry "
        "to RENDERED_SHA256; do not edit an existing entry."
    )


def test_the_rendering_ignores_the_sqlite_library(monkeypatch):
    """The process's SQLite version reaches nothing the mechanism renders."""
    rendered = []
    for version, info in (("3.35.5", (3, 35, 5)), ("3.53.1", (3, 53, 1))):
        monkeypatch.setattr(sqlite3, "sqlite_version", version)
        monkeypatch.setattr(sqlite3, "sqlite_version_info", info)
        rendered.append((
            edge_order_mechanism("sqlite"),
            edge_order_derived_sql("sqlite", "properties"),
        ))
    assert rendered[0] == rendered[1]


def test_the_sqlite_guard_is_one_argument_json_valid():
    """One guard, rendered exactly, in every trigger and in the backfill."""
    derived = edge_order_derived_sql("sqlite", "NEW.properties")
    value = "json_extract(NEW.properties, '$.recorded_at')"
    assert derived == (
        "CASE WHEN json_valid(NEW.properties) THEN "
        "CASE WHEN json_type(NEW.properties, '$.recorded_at') = 'text' "
        f"AND NOT hex(replace(replace({value}, X'DA', X'00'), X'DB', X'00')) "
        "GLOB '*ED[AB]*' "
        f"THEN {value} END END"
    )
    for obj in edge_order_mechanism("sqlite"):
        assert derived in obj.ddl, obj.name


@pytest.mark.parametrize("backend", ["mysql", "", None])
def test_an_unknown_backend_is_refused(backend):
    with pytest.raises(ValueError, match="no edge order mechanism"):
        edge_order_mechanism(backend)
    with pytest.raises(ValueError, match="no edge order mechanism"):
        edge_order_derived_sql(backend, "properties")


def _derive(connection, document):
    derived = edge_order_derived_sql("sqlite", "?")
    return connection.execute(
        f"SELECT {derived}", (document,) * derived.count("?")
    ).fetchone()[0]


#: Documents Python's ``json.dumps`` writes for a float that is not finite.
_NOT_FINITE = [
    json.dumps({"recorded_at": "2026-01-01", "score": value})
    for value in (float("nan"), float("inf"), float("-inf"))
]


def test_json_valid_refuses_nan_and_infinity_on_this_sqlite():
    """C2 of rv-4283-3, on the library this process runs.

    ``json_type`` reads these from SQLite 3.42.0, as JSON5; one-argument
    ``json_valid`` refuses them, so the rule gives NULL. This checks the
    library the process runs; the same was measured on SQLite 3.35.5, 3.37.2,
    3.40.0, 3.45.1, 3.46.1, 3.50.4 and 3.53.1 (#4283).
    """
    connection = sqlite3.connect(":memory:")
    try:
        version = connection.execute("SELECT sqlite_version()").fetchone()[0]
        for document in _NOT_FINITE:
            assert any(token in document for token in ("NaN", "Infinity")), document
            assert connection.execute("SELECT json_valid(?)", (document,)).fetchone()[0] == 0, (
                version, document,
            )
            assert _derive(connection, document) is None, (version, document)
        assert _derive(connection, json.dumps({"recorded_at": "2026-01-01"})) == "2026-01-01"
    finally:
        connection.close()


#: Documents the guard must refuse, accept, or survive without raising.
_DOCUMENTS = [
    *_NOT_FINITE,
    '{"recorded_at": "2026"}',
    '{recorded_at: "2026"}',
    '{"recorded_at": "2026",}',
    "{'recorded_at': '2026'}",
    '{"recorded_at": "2026"} // a comment',
    '{"recorded_at": "2026", "h": 0x1F}',
    '{"recorded_at": ',
    "",
    "[" * 1001 + "]" * 1001,
    "[" * 100_000 + "]" * 100_000,
    "[1]",
    '"2026"',
    '{"recorded_at": 7}',
    '{"recorded_at": "a\tb"}',
    '{"recorded_at": "\\ud800"}',
    '{"recorded_at": "2026\\udfff\\ud800"}',
    '{"recorded_at": "\\ud83d\\ude00"}',
    '{"recorded_at": "2026", "s": "\\ud800"}',
    None,
    b'{"recorded_at": "2026"}',
    b"\x00\x01",
    b'{"ab":1}',
    7,
]


#: An encoded surrogate: the byte ED, then a byte from A0 to BF.
_ENCODED_SURROGATE = re.compile(rb"\xed[\xa0-\xbf]")


def test_the_rule_reads_only_what_json_valid_accepts_and_never_raises():
    """C1 and C2 on SQLite, against the library the process runs.

    Where ``json_valid`` refuses a document the value is NULL; where it
    accepts one, the value is what ``json_type`` / ``json_extract`` read, a
    string or NULL, and NULL for a string holding an encoded surrogate.
    Evaluating the rule never raises.
    """
    connection = sqlite3.connect(":memory:")
    derived = edge_order_derived_sql("sqlite", "?")
    try:
        for document in _DOCUMENTS:
            # As bytes, as json_extract's value is read below: it can hold a
            # surrogate's encoding, which Python cannot decode as text.
            value = connection.execute(
                f"SELECT CAST(({derived}) AS BLOB)", (document,) * derived.count("?")
            ).fetchone()[0]
            if not connection.execute("SELECT json_valid(?)", (document,)).fetchone()[0]:
                assert value is None, document
                continue
            kind, text = connection.execute(
                "SELECT json_type(?, '$.recorded_at'), "
                "CAST(json_extract(?, '$.recorded_at') AS BLOB)",
                (document, document),
            ).fetchone()
            readable = kind == "text" and not _ENCODED_SURROGATE.search(text)
            assert value == (text if readable else None), document
    finally:
        connection.close()


def test_the_surrogate_check_matches_the_byte_pair_and_nothing_else():
    """Every two-byte sequence, at an even and at an odd offset.

    The check reads the bytes through ``hex``, whose digit pairs a GLOB
    cannot count; an odd offset is where it could match what is not an
    encoded surrogate (a byte ending in E, then DA or DB).
    """
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE TEMP TABLE sample (v BLOB)")
        samples = [
            prefix + bytes((first, second))
            for prefix in (b"", b"~")
            for first in range(256)
            for second in range(256)
        ]
        connection.executemany("INSERT INTO sample VALUES (?)", [(v,) for v in samples])
        check = _holds_encoded_surrogate_sql("CAST(v AS TEXT)")
        results = connection.execute(f"SELECT v, {check} FROM sample").fetchall()
        assert len(results) == len(samples)
        wrong = [
            value.hex() for value, holds in results
            if bool(holds) != bool(_ENCODED_SURROGATE.search(value))
        ]
        assert wrong == []
    finally:
        connection.close()


def test_a_stamp_has_no_value_exactly_when_it_holds_a_lone_surrogate():
    """Every code point of the Basic Multilingual Plane, escaped, as a stamp.

    Alone, after ``~`` (a byte ending in E) and after U+00CE (whose encoding
    ends in the byte 8E): the stamp is that text, except where the code point
    is a surrogate, where it has no value. A surrogate pair is one character.
    """
    connection = sqlite3.connect(":memory:")
    derived = edge_order_derived_sql("sqlite", "document")
    try:
        connection.execute("CREATE TEMP TABLE sample (document TEXT, want TEXT)")
        samples = []
        for code_point in range(1, 0x10000):
            for prefix in ("", "~", "\u00ce"):
                document = json.dumps({"recorded_at": prefix + chr(code_point)})
                surrogate = 0xD800 <= code_point <= 0xDFFF
                samples.append((document, None if surrogate else prefix + chr(code_point)))
        samples.append(('{"recorded_at": "\\ud83d\\ude00"}', "\U0001F600"))
        samples.append(('{"recorded_at": "\\ud83d\\ud83d\\ude00"}', None))
        # The documents are ASCII: json.dumps escapes every other character.
        connection.executemany("INSERT INTO sample VALUES (?, ?)", samples)
        wrong = connection.execute(
            f"SELECT document, want, CAST(({derived}) AS BLOB) FROM sample "
            f"WHERE ({derived}) IS NOT want"
        ).fetchall()
        assert wrong == []
    finally:
        connection.close()
