"""``graph_edges.recorded_at``: the edge order the database derives (#4283).

:meth:`AsyncGraphStore.query_in_edges` pages one target's in-edges newest
first by their ``recorded_at`` stamp, edges without one last, then by source.
Until #4283 the stamp was computed on every read from each edge's JSON
``properties``. No index could serve that, so every page read every in-edge of
the target, evaluated the JSON on each and sorted them all before ``LIMIT``.
The stamp is now a column, indexed in the order the read asks for, and a page
reads only the index entries it returns.

**The database fills the column; no writer does.** ``graph_edges`` has more
than one writer: the graph store's upsert, the identity importer's ``INSERT``
and ``UPDATE``, the continuity verifier's migration record, and raw SQL. A
column every writer had to fill would be wrong wherever one forgot, and a
test listing the known writers cannot catch an unknown one. So triggers
derive it on every insert, and on every update that names ``properties`` or
``recorded_at``, and no writer can skip the derivation (rv-4283-1, rv-4283-2).
Once the writing statement has finished, the row holds the derived value,
whatever value a writer supplied. On PostgreSQL a ``BEFORE`` trigger sets it
before the row is written, so the statement itself sees it too (a
``RETURNING`` clause reports it). SQLite cannot assign a row in a ``BEFORE``
trigger, so an ``AFTER`` trigger corrects the row once it is written: the
statement that wrote it does not see the correction, and its ``RETURNING``
clause reports the value the statement wrote.

**One rule** (C1): the column is the string value of ``properties.recorded_at``
when that string is at most :data:`EDGE_ORDER_MAX_STAMP_BYTES` (64) bytes of
UTF-8. Anything else is NULL: a missing key, a value that is not a string, a
longer string, NULL properties, and a document the backend refuses as JSON.
The read before #4283 raised on a document it could not parse; the column
is NULL for it instead, because a trigger must never fail a write that
succeeds without it (C2). So each backend is asked whether it accepts the
document before it is asked for the value:

- PostgreSQL accepts what ``::jsonb`` parses. The cast raises on anything
  else, so the rule runs inside a plpgsql block that turns exactly those
  errors into NULL.
- SQLite accepts what one-argument ``json_valid`` accepts; the same guard is
  used whatever the library (rv-4283-3). It accepts RFC 8259 text only, so it
  refuses the JSON5 that ``json_type`` reads from SQLite 3.42.0, including the
  ``NaN`` and ``Infinity`` that Python's ``json.dumps`` writes for a float
  that is not finite. ``json_type`` and ``json_extract`` are never asked to
  parse a document it refused, and they did not raise on one it accepted in
  the measurements: 40 documents on SQLite 3.35.5, 3.37.2, 3.40.0, 3.45.1,
  3.46.1, 3.50.4 and 3.53.1, and 200 BLOBs holding JSON text on 3.35.5,
  3.37.2, 3.40.0, 3.45.1 and 3.50.4.

**The column holds only text a reader can decode.** SQLite's ``json_extract``
decodes an escaped lone surrogate (``"\\ud800"``) to the surrogate's three-byte
encoding, which is not UTF-8: a column holding it could not be read as text,
so a generic reader of the table (``SELECT *``, the Database Explorer) would
fail on an edge whose ``properties`` it reads without error. So on SQLite a
stamp whose bytes hold an encoded surrogate is NULL, as PostgreSQL's is: jsonb
refuses the escape, and the whole document with it. What is left is a
document whose own bytes are not UTF-8, which SQLite's JSON functions do not
check: a writer that binds ``properties`` as such bytes stores them in the
column too. Every in-tree writer binds the text ``json.dumps`` makes, which
escapes every character outside ASCII.

**A stamp is at most 64 bytes** (rv-4283-5). The index holds the stamp, and
a PostgreSQL btree index row is capped at 2,704 bytes: without a bound, an
edge whose stamp is a long incompressible string would fail its write at the
index, outside the trigger's guard, and an existing one would stop every boot
at ``CREATE INDEX``. So a string over 64 bytes orders as unstamped, as a
non-string does, on both backends. Exactly 64 bytes is kept. The length is
counted in bytes, not characters, on both: ``octet_length`` on PostgreSQL, and
the length of the value cast to a BLOB on SQLite, where ``length`` of text
counts characters and stops at a NUL. Both count bytes of the database's
text encoding: UTF-8 in a SQLite database Kestrel creates, and in a
PostgreSQL database created with the UTF8 encoding. The store's only writer
of stamped edges writes ``datetime.now(timezone.utc).isoformat()``, at most
32 bytes. The bound is part of the rule the triggers and the backfill share,
so the two cannot differ on it. It bounds the stamp only: the index also
holds ``target_id``, ``label`` and ``source_id``, and
``STORAGE_ARCHITECTURE.md`` says what a long key does.

The classes of document each backend refuses are listed in
``docs/architecture/storage/STORAGE_ARCHITECTURE.md``. A refused document's
edge orders as unstamped on that backend, and no write raises on one.

**The rule's text does not depend on the SQLite library.** The DDL, the
object names and the backfill marker are the same for every library, so a
database file opened by one library and then another runs the same rule
throughout, and no boot derives its edges again because the library changed.
What the rule gives can still differ by library where the libraries' JSON
functions differ: two classes of document, which the storage document names
(``json_valid``'s nesting limit, and ``json_extract`` on a string holding an
escaped NUL).

**Versioned names.** Every object of the mechanism (each trigger, and on
PostgreSQL each function) and its backfill marker is named
:data:`EDGE_ORDER_NAME_PREFIX`, then ``v`` and :data:`EDGE_ORDER_VERSION`, then
its role (rv-4283-4). The version is a constant of the build, not a
fingerprint computed at boot: ``tests/unit/test_graph_edge_order.py`` pins a
hash of what each backend renders to it, and fails when the rendering changes
and the version does not. A change to the rule therefore renames every object
and the marker.

**How the objects are kept current.** Boot compares the installed objects and
markers with this build's by name, and changes nothing when they match. Any
trigger, function or ``schema_backfills`` marker carrying the prefix that is
not this build's is retired, in the transaction that installs this build's
objects, so another version's triggers never fire beside these. A boot that
changes the set of triggers clears the marker too, so every edge is derived
again under the installed rule. Because the marker carries the version, a
walker of another version finishing after this version's install marks its
own version done, never this one.

**A page position is the column, read back.** The read never derives a stamp
again in Python: a second implementation of the rule would disagree with the
column on exactly the refused documents, and a page started from a position
cut by the other rule starts before edges already read, so the read never
ends. The stamp is selected and bound as plain text on both backends; an
embedded NUL, which SQLite 3.45.1 and later keep in a stamp, survives both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .session_grouping import bytewise_sql

#: The edge property the read orders by, and the column the database derives
#: from it. One name for both: the column is that property, materialised.
EDGE_ORDER_PROPERTY = "recorded_at"
EDGE_ORDER_COLUMN = EDGE_ORDER_PROPERTY

#: The longest stamp the column holds, in bytes of the database's text
#: encoding: UTF-8 in the databases the module docstring names (rv-4283-5). A
#: longer string orders as unstamped. Part of the rendered rule, so a change
#: to it is a change of version.
EDGE_ORDER_MAX_STAMP_BYTES = 64

#: The table the column, its triggers and its index live on.
EDGE_TABLE = "graph_edges"

#: Every trigger (and, on PostgreSQL, every function) of the mechanism and
#: its backfill marker is named with this prefix, then the version, then its
#: role. A trigger, function or marker with the prefix that is not one of this
#: build's is not current, and boot retires it.
EDGE_ORDER_NAME_PREFIX = "graph_edges_recorded_at_"

#: The version of everything the mechanism renders: the trigger and function
#: DDL, the backfill's value SQL and the marker. It is in every object's name
#: and in the marker's. Bump it with any change to what is rendered; a test
#: pins a hash of each backend's rendering to it (rv-4283-4).
EDGE_ORDER_VERSION = 1

#: The ``migration_lock`` the column and its triggers are installed under.
#: Deliberately not versioned: it is what serializes one version's install
#: against another's.
EDGE_ORDER_MECHANISM_LOCK = "graph_edges_recorded_at_4283"

#: The index family that serves the read; ``ensure_index`` appends the
#: fingerprint of its definition, as it does for every index it creates.
EDGE_ORDER_INDEX = "idx_graph_edges_target_recorded_at"

#: Rows the backfill walks per transaction. Each batch is its own
#: ``migration_lock`` transaction, so no lock is held across the whole table.
EDGE_ORDER_BACKFILL_BATCH = 1000

#: The PostgreSQL error classes a malformed document raises when cast to
#: ``jsonb``, which the derivation turns into NULL. ``data_exception`` (class
#: 22) is invalid syntax (22P02), an unsupported escape (22P05) and a number
#: out of range (22003); ``program_limit_exceeded`` (class 54) is nesting past
#: the stack limit (54001) and a document past jsonb's size limits (54000).
#: These two classes are caught whole; no other error is.
_POSTGRES_MALFORMED_DOCUMENT = "data_exception OR program_limit_exceeded"

_DOLLAR_QUOTE = "$kestrel_edge_order$"

_BACKENDS = ("postgres", "sqlite")


@dataclass(frozen=True)
class EdgeOrderObject:
    """One database object of the mechanism.

    ``arguments`` is a PostgreSQL function's identity argument list as
    ``pg_get_function_identity_arguments`` reports it, which is what tells
    overloads of one name apart; it is empty for a trigger.
    """

    kind: str  # "function" or "trigger"
    role: str
    name: str
    ddl: str
    arguments: str = ""


def _require_backend(backend_type: str) -> None:
    if backend_type not in _BACKENDS:
        raise ValueError(f"no edge order mechanism for backend {backend_type!r}")


def _name(role: str) -> str:
    """The name of this version's object (or marker) with ``role``.

    The version is read when the name is made, not when the module is
    imported, so every name follows :data:`EDGE_ORDER_VERSION`.
    """
    return f"{EDGE_ORDER_NAME_PREFIX}v{EDGE_ORDER_VERSION}_{role}"


def edge_order_backfill_marker() -> str:
    """This version's ``schema_backfills`` marker, and the lock its batches hold.

    It carries the version, so a walker of one version can only ever mark
    that version's backfill done (rv-4283-4).
    """
    return _name("backfill")


def _holds_encoded_surrogate_sql(value: str) -> str:
    """SQLite: whether ``value``'s bytes hold an encoded surrogate.

    A surrogate (U+D800 to U+DFFF) is encoded as the byte ED followed by a
    byte from A0 to BF. In UTF-8 the byte ED only ever leads a character,
    followed by a byte from 80 to 9F, so in text that is otherwise UTF-8 that
    pair is exactly an encoded surrogate. ``hex`` spells each byte as
    two digits, so the pair is ``ED`` then ``A`` or ``B`` at an even offset.
    A GLOB cannot count offsets, and the one way it could match at an odd
    offset is a byte ending in E followed by the byte DA or DB. Those two
    bytes are replaced by NUL first, which moves no other byte, so what the
    GLOB matches is the pair and nothing else.
    """
    return (
        f"hex(replace(replace({value}, X'DA', X'00'), X'DB', X'00')) "
        "GLOB '*ED[AB]*'"
    )


def _within_stamp_bound_sql(backend_type: str, value: str) -> str:
    """Whether the string ``value`` is at most :data:`EDGE_ORDER_MAX_STAMP_BYTES` bytes.

    Bytes on both backends, never characters (rv-4283-5). PostgreSQL's
    ``octet_length`` counts the bytes of text. SQLite's ``length`` counts the
    characters of text and stops at a NUL, but counts every byte of a BLOB,
    so the value is cast to one first.
    """
    if backend_type == "postgres":
        return f"octet_length({value}) <= {EDGE_ORDER_MAX_STAMP_BYTES}"
    return f"length(CAST({value} AS BLOB)) <= {EDGE_ORDER_MAX_STAMP_BYTES}"


def _string_stamp_sql(backend_type: str, document: str) -> str:
    """``document``'s JSON ``recorded_at`` when it is a short string, else NULL.

    The one derivation: every SQLite trigger, both PostgreSQL functions (the
    trigger function and the backfill's value function) and the SQLite
    backfill render this. Only a string of at most
    :data:`EDGE_ORDER_MAX_STAMP_BYTES` bytes is read. ``json_extract`` returns a number as a number on SQLite and PostgreSQL's
    ``->>`` returns its text, so the two would order it differently; only
    string values are read. On PostgreSQL this expression raises on text that
    is not JSON, so it is only ever evaluated inside the guarded functions
    below. On SQLite the guard is the CASE that runs first, one-argument
    ``json_valid``, so ``json_type`` is never reached for a document it
    refused; a string holding an encoded surrogate is NULL too (the module
    docstring says why). The bound is written before the surrogate check, so
    that SQLite, which stops at the first false term, does not hex a long
    string; the value does not depend on the order.
    """
    _require_backend(backend_type)
    if backend_type == "postgres":
        value = f"({document}::jsonb)->>'{EDGE_ORDER_PROPERTY}'"
        return (
            f"CASE WHEN jsonb_typeof(({document}::jsonb)->'{EDGE_ORDER_PROPERTY}') "
            f"= 'string' AND {_within_stamp_bound_sql(backend_type, value)} "
            f"THEN {value} END"
        )
    value = f"json_extract({document}, '$.{EDGE_ORDER_PROPERTY}')"
    return (
        f"CASE WHEN json_valid({document}) THEN "
        f"CASE WHEN json_type({document}, '$.{EDGE_ORDER_PROPERTY}') = 'text' "
        f"AND {_within_stamp_bound_sql(backend_type, value)} "
        f"AND NOT {_holds_encoded_surrogate_sql(value)} "
        f"THEN {value} END END"
    )


def edge_order_mechanism(backend_type: str) -> Tuple[EdgeOrderObject, ...]:
    """Every object of the mechanism, in creation order: functions first."""
    _require_backend(backend_type)
    if backend_type == "postgres":
        # The trigger function evaluates the rule itself rather than calling
        # the value function: a call would be resolved through the writing
        # session's search_path, and a writer whose path did not reach this
        # schema would then fail its write. Both bodies are rendered from the
        # one rule above, with the one list of errors that mean "not JSON".
        value, stamp = _name("value"), _name("stamp")
        return (
            EdgeOrderObject(
                "function",
                "value",
                value,
                f"CREATE OR REPLACE FUNCTION {value}(document text) "
                "RETURNS text LANGUAGE plpgsql IMMUTABLE STRICT AS "
                f"{_DOLLAR_QUOTE} BEGIN "
                f"RETURN {_string_stamp_sql(backend_type, 'document')}; "
                f"EXCEPTION WHEN {_POSTGRES_MALFORMED_DOCUMENT} THEN RETURN NULL; "
                f"END; {_DOLLAR_QUOTE}",
                arguments="document text",
            ),
            EdgeOrderObject(
                "function",
                "stamp",
                stamp,
                f"CREATE OR REPLACE FUNCTION {stamp}() "
                "RETURNS trigger LANGUAGE plpgsql AS "
                f"{_DOLLAR_QUOTE} BEGIN BEGIN "
                f"NEW.{EDGE_ORDER_COLUMN} := "
                f"{_string_stamp_sql(backend_type, 'NEW.properties')}; "
                f"EXCEPTION WHEN {_POSTGRES_MALFORMED_DOCUMENT} THEN "
                f"NEW.{EDGE_ORDER_COLUMN} := NULL; "
                f"END; RETURN NEW; END; {_DOLLAR_QUOTE}",
            ),
            EdgeOrderObject(
                "trigger",
                "stamp",
                stamp,
                f"CREATE TRIGGER {stamp} "
                f"BEFORE INSERT OR UPDATE OF properties, {EDGE_ORDER_COLUMN} "
                f"ON {EDGE_TABLE} FOR EACH ROW "
                f"EXECUTE FUNCTION {stamp}()",
            ),
        )
    # SQLite cannot assign NEW in a BEFORE trigger, so the row is corrected
    # right after it lands, inside the same statement. The WHEN clause is what
    # makes the trigger's own UPDATE end the recursion: that UPDATE names
    # ``recorded_at``, fires the update trigger, and finds the value already
    # derived. It holds whether or not ``recursive_triggers`` is on.
    derived = _string_stamp_sql(backend_type, "NEW.properties")
    body = (
        f"FOR EACH ROW WHEN NEW.{EDGE_ORDER_COLUMN} IS NOT ({derived}) BEGIN "
        f"UPDATE {EDGE_TABLE} SET {EDGE_ORDER_COLUMN} = ({derived}) "
        "WHERE source_id = NEW.source_id AND target_id = NEW.target_id "
        "AND label = NEW.label; END"
    )
    insert, update = _name("insert"), _name("update")
    return (
        EdgeOrderObject(
            "trigger", "insert", insert,
            f"CREATE TRIGGER {insert} AFTER INSERT ON {EDGE_TABLE} " + body,
        ),
        EdgeOrderObject(
            "trigger", "update", update,
            f"CREATE TRIGGER {update} "
            f"AFTER UPDATE OF properties, {EDGE_ORDER_COLUMN} ON {EDGE_TABLE} " + body,
        ),
    )


def edge_order_derived_sql(backend_type: str, document: str) -> str:
    """SQL deriving the column's value from ``document``, for the backfill.

    The same rule the triggers apply. On PostgreSQL it calls the guarded value
    function, since the rule cannot be a plain expression there: the cast
    raises on text that is not JSON.
    """
    _require_backend(backend_type)
    if backend_type == "postgres":
        return f"{_name('value')}({document})"
    return _string_stamp_sql(backend_type, document)


def edge_order_terms(backend_type: str) -> Tuple[str, str]:
    """The stamp and source as the read compares them: by code point."""
    return (
        bytewise_sql(backend_type, EDGE_ORDER_COLUMN),
        bytewise_sql(backend_type, "source_id"),
    )


def edge_order_by_sql(backend_type: str) -> str:
    """The read's ``ORDER BY``: newest stamp first, unstamped last, then source."""
    stamp, source = edge_order_terms(backend_type)
    return f"{stamp} DESC NULLS LAST, {source}"


def edge_order_index_columns(backend_type: str) -> str:
    """The index columns that serve :func:`edge_order_by_sql` for one target and label.

    The same terms as the ``ORDER BY``. SQLite's index syntax has no NULLS
    clause, and its DESC already puts NULL last.
    """
    stamp, source = edge_order_terms(backend_type)
    nulls = " NULLS LAST" if backend_type == "postgres" else ""
    return f"target_id, label, {stamp} DESC{nulls}, {source}"


__all__ = [
    "EDGE_ORDER_BACKFILL_BATCH",
    "EDGE_ORDER_COLUMN",
    "EDGE_ORDER_INDEX",
    "EDGE_ORDER_MAX_STAMP_BYTES",
    "EDGE_ORDER_MECHANISM_LOCK",
    "EDGE_ORDER_NAME_PREFIX",
    "EDGE_ORDER_PROPERTY",
    "EDGE_ORDER_VERSION",
    "EDGE_TABLE",
    "EdgeOrderObject",
    "edge_order_backfill_marker",
    "edge_order_by_sql",
    "edge_order_derived_sql",
    "edge_order_index_columns",
    "edge_order_mechanism",
    "edge_order_terms",
]
