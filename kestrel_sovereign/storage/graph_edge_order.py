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
``recorded_at``: a value a writer supplies is replaced by the derived one, and
no writer can skip the derivation (rv-4283-1, rv-4283-2).

**One rule** (C1): the column is the string value of ``properties.recorded_at``
as the backend's own JSON reader extracts it, which is the rule the read
applied before #4283. Anything else is NULL: a missing key, a value that is
not a string, NULL properties, or a document that reader does not parse. The
old read raised on such a document; it now gives NULL, because a trigger must
never fail a write that succeeds without it (C2). So the reader is asked
whether it parses a document before it is asked for the value:

- PostgreSQL's reader is ``::jsonb``. The cast raises on a document it
  refuses, so the rule runs inside a plpgsql block that turns exactly those
  errors into NULL.
- SQLite's reader is ``json_type`` / ``json_extract``. From SQLite 3.42.0
  they read JSON5, which includes the ``NaN`` and ``Infinity`` that Python's
  ``json.dumps`` writes for a float that is not finite; one-argument
  ``json_valid`` refuses JSON5, so it is not the guard there.
  ``json_error_position(doc) = 0`` is: it holds exactly when ``json_type``
  parses the document, and it arrived in 3.42.0 with JSON5. Before 3.42.0
  ``json_valid`` holds exactly when ``json_type`` parses, and
  ``json_error_position`` does not exist. Both were measured against
  ``json_type`` on SQLite 3.40.0, 3.45.1 and 3.50.4.

The two readers disagree on what parses. PostgreSQL refuses JSON5 (``NaN``,
``Infinity``, unquoted keys, trailing commas), a ``\\u0000`` escape, a lone
surrogate escape and a number past ``numeric``'s range, all of which SQLite
3.42.0 and later read; SQLite 3.42.0 and later refuse nesting deeper than
1000, which PostgreSQL reads up to its stack limit. Such a document's edge
orders as unstamped on the backend that refuses it, where the old read
raised.

**The SQLite library is part of the mechanism.** Its DDL is rendered for the
library that installs it (:class:`EdgeOrderDialect`), and a trigger that
called a function its library lacks would fail every write. The DDL's
fingerprint names every object, so a database opened by a library on the
other side of 3.42.0 finds triggers of another fingerprint when it boots,
replaces them before Kestrel writes to the table, and derives its edges
again. What that cannot cover: two processes whose libraries straddle 3.42.0
writing one database file at the same time. The older library cannot compile
the triggers the newer one installed, so its inserts into ``graph_edges`` and
its updates of ``properties`` fail until its next boot installs its own.

**A page position is the column, read back.** The read never derives a stamp
again in Python: a second implementation of the rule would disagree with the
column on exactly the documents above, and a page started from a position cut
by the other rule starts before edges already read, so the read never ends.
On SQLite the column can hold text Python's driver refuses to decode, since a
lone surrogate escape is stored as its three-byte encoding. So the stamp
travels as bytes there: selected as a BLOB, decoded with ``surrogatepass``,
and bound back as bytes cast to TEXT, which compares byte for byte as the
column does (:func:`edge_order_stamp_select`, :func:`edge_order_stamp_value`).

**How the objects are kept current.** Each name carries a fingerprint of the
whole mechanism, so a changed rule is a changed name and the objects of a
superseded rule are found by enumeration and retired, as the #2998 change-stamp
triggers are. The backfill's completion marker carries the same fingerprint,
so a changed rule is derived again for every existing row.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .session_grouping import bytewise_sql

#: The edge property the read orders by, and the column the database derives
#: from it. One name for both: the column is that property, materialised.
EDGE_ORDER_PROPERTY = "recorded_at"
EDGE_ORDER_COLUMN = EDGE_ORDER_PROPERTY

#: The table the column, its triggers and its index live on.
EDGE_TABLE = "graph_edges"

#: Every trigger (and, on PostgreSQL, every function) of the mechanism is
#: named with this prefix, then its role, then the mechanism's fingerprint.
EDGE_ORDER_NAME_PREFIX = "graph_edges_recorded_at_"

#: The ``migration_lock`` the column and its triggers are installed under.
EDGE_ORDER_MECHANISM_LOCK = "graph_edges_recorded_at_4283"

#: The index family that serves the read; ``ensure_index`` appends the
#: fingerprint of its definition.
EDGE_ORDER_INDEX = "idx_graph_edges_target_recorded_at"

#: Rows the backfill walks per transaction. Each batch is its own
#: ``migration_lock`` transaction, so no lock is held across the whole table.
EDGE_ORDER_BACKFILL_BATCH = 1000

#: The PostgreSQL error classes a malformed document raises when cast to
#: ``jsonb``, which the derivation turns into NULL. ``data_exception`` (class
#: 22) is invalid syntax (22P02), an unsupported escape (22P05) and a number
#: out of range (22003); ``program_limit_exceeded`` (class 54) is nesting past
#: the stack limit (54001) and a document past jsonb's size limits (54000).
#: Nothing else is caught.
_POSTGRES_MALFORMED_DOCUMENT = "data_exception OR program_limit_exceeded"

_DOLLAR_QUOTE = "$kestrel_edge_order$"

#: The SQLite release whose JSON functions first read JSON5, and the release
#: that added ``json_error_position``.
SQLITE_JSON5_VERSION: Tuple[int, int, int] = (3, 42, 0)


@dataclass(frozen=True)
class EdgeOrderDialect:
    """The database the mechanism's DDL is rendered for.

    ``sqlite_version`` is the version of the SQLite library that runs the
    triggers, as its ``sqlite_version()`` reports it; it is ``None`` on
    PostgreSQL, whose rule does not depend on a server version.
    """

    backend_type: str
    sqlite_version: Optional[Tuple[int, int, int]] = None

    def __post_init__(self) -> None:
        if self.backend_type == "postgres":
            if self.sqlite_version is not None:
                raise ValueError("a PostgreSQL edge order dialect has no SQLite version")
            return
        if self.backend_type != "sqlite":
            raise ValueError(f"no edge order mechanism for backend {self.backend_type!r}")
        version = self.sqlite_version
        if not (
            isinstance(version, tuple)
            and len(version) == 3
            and all(isinstance(part, int) and not isinstance(part, bool) for part in version)
        ):
            raise ValueError(
                "a SQLite edge order dialect names its library version as three "
                f"integers, got {version!r}"
            )

    @classmethod
    def sqlite(cls, version: str) -> "EdgeOrderDialect":
        """The dialect of the SQLite library whose ``sqlite_version()`` is ``version``."""
        parts = str(version).split(".")
        if len(parts) < 3 or not all(part.isdigit() for part in parts[:3]):
            raise ValueError(f"not a SQLite version: {version!r}")
        return cls("sqlite", (int(parts[0]), int(parts[1]), int(parts[2])))

    @property
    def reads_json5(self) -> bool:
        """Whether the backend's JSON reader reads JSON5: SQLite 3.42.0 and later."""
        return (
            self.backend_type == "sqlite"
            and self.sqlite_version is not None
            and self.sqlite_version >= SQLITE_JSON5_VERSION
        )


@dataclass(frozen=True)
class EdgeOrderObject:
    """One database object of the mechanism, its name resolved."""

    kind: str  # "function" or "trigger"
    role: str
    name: str
    ddl: str


def _string_stamp_sql(dialect: EdgeOrderDialect, document: str) -> str:
    """``document``'s JSON ``recorded_at`` when it is a string, else NULL.

    The rule ``query_in_edges`` ordered by before #4283. ``json_extract``
    returns a number as a number on SQLite and PostgreSQL's ``->>`` returns
    its text, so the two would order it differently; only string values are
    read. On PostgreSQL this expression raises on text that is not JSON, so it
    is only ever evaluated inside the guarded functions below. On SQLite the
    guard is the CASE that runs first: whether ``json_type`` parses the
    document, asked of the same library (see the module docstring), so
    ``json_type`` is never reached for a document it would raise on.
    """
    if dialect.backend_type == "postgres":
        return (
            f"CASE WHEN jsonb_typeof(({document}::jsonb)->'{EDGE_ORDER_PROPERTY}') "
            f"= 'string' THEN ({document}::jsonb)->>'{EDGE_ORDER_PROPERTY}' END"
        )
    parses = (
        f"json_error_position({document}) = 0"
        if dialect.reads_json5
        else f"json_valid({document})"
    )
    return (
        f"CASE WHEN {parses} THEN "
        f"CASE WHEN json_type({document}, '$.{EDGE_ORDER_PROPERTY}') = 'text' "
        f"THEN json_extract({document}, '$.{EDGE_ORDER_PROPERTY}') END END"
    )


def _templates(dialect: EdgeOrderDialect) -> Tuple[Tuple[str, str, str], ...]:
    """``(kind, role, DDL)`` with every object name still a placeholder.

    The placeholders are what lets the fingerprint cover the DDL without
    depending on itself.
    """
    if dialect.backend_type == "postgres":
        # The trigger function evaluates the rule itself rather than calling
        # the value function: a call would be resolved through the writing
        # session's search_path, and a writer whose path did not reach this
        # schema would then fail its write. Both bodies are rendered from the
        # one rule above, with the one list of errors that mean "not JSON".
        return (
            (
                "function",
                "value",
                "CREATE OR REPLACE FUNCTION {function_value}(document text) "
                "RETURNS text LANGUAGE plpgsql IMMUTABLE STRICT AS "
                f"{_DOLLAR_QUOTE} BEGIN "
                f"RETURN {_string_stamp_sql(dialect, 'document')}; "
                f"EXCEPTION WHEN {_POSTGRES_MALFORMED_DOCUMENT} THEN RETURN NULL; "
                f"END; {_DOLLAR_QUOTE}",
            ),
            (
                "function",
                "stamp",
                "CREATE OR REPLACE FUNCTION {function_stamp}() "
                "RETURNS trigger LANGUAGE plpgsql AS "
                f"{_DOLLAR_QUOTE} BEGIN BEGIN "
                f"NEW.{EDGE_ORDER_COLUMN} := "
                f"{_string_stamp_sql(dialect, 'NEW.properties')}; "
                f"EXCEPTION WHEN {_POSTGRES_MALFORMED_DOCUMENT} THEN "
                f"NEW.{EDGE_ORDER_COLUMN} := NULL; "
                f"END; RETURN NEW; END; {_DOLLAR_QUOTE}",
            ),
            (
                "trigger",
                "stamp",
                "CREATE TRIGGER {trigger_stamp} "
                f"BEFORE INSERT OR UPDATE OF properties, {EDGE_ORDER_COLUMN} "
                f"ON {EDGE_TABLE} FOR EACH ROW "
                "EXECUTE FUNCTION {function_stamp}()",
            ),
        )
    # SQLite cannot assign NEW in a BEFORE trigger, so the row is corrected
    # right after it lands, inside the same statement. The WHEN clause is what
    # makes the trigger's own UPDATE end the recursion: that UPDATE names
    # ``recorded_at``, fires the update trigger, and finds the value already
    # derived. It holds whether or not ``recursive_triggers`` is on.
    derived = _string_stamp_sql(dialect, "NEW.properties")
    body = (
        f"FOR EACH ROW WHEN NEW.{EDGE_ORDER_COLUMN} IS NOT ({derived}) BEGIN "
        f"UPDATE {EDGE_TABLE} SET {EDGE_ORDER_COLUMN} = ({derived}) "
        "WHERE source_id = NEW.source_id AND target_id = NEW.target_id "
        "AND label = NEW.label; END"
    )
    return (
        (
            "trigger",
            "insert",
            "CREATE TRIGGER {trigger_insert} " f"AFTER INSERT ON {EDGE_TABLE} " + body,
        ),
        (
            "trigger",
            "update",
            "CREATE TRIGGER {trigger_update} "
            f"AFTER UPDATE OF properties, {EDGE_ORDER_COLUMN} ON {EDGE_TABLE} " + body,
        ),
    )


def edge_order_fingerprint(dialect: EdgeOrderDialect) -> str:
    """A short digest of the mechanism's DDL for ``dialect``."""
    material = "\n".join(
        [dialect.backend_type] + [ddl for _kind, _role, ddl in _templates(dialect)]
    ).encode("utf-8")
    return hashlib.blake2s(material, digest_size=4).hexdigest()


def edge_order_mechanism(dialect: EdgeOrderDialect) -> Tuple[EdgeOrderObject, ...]:
    """Every object of the mechanism, in creation order: functions first."""
    templates = _templates(dialect)
    stamp = edge_order_fingerprint(dialect)
    names: Dict[str, str] = {
        f"{kind}_{role}": f"{EDGE_ORDER_NAME_PREFIX}{role}_{stamp}"
        for kind, role, _ddl in templates
    }
    return tuple(
        EdgeOrderObject(kind, role, names[f"{kind}_{role}"], ddl.format(**names))
        for kind, role, ddl in templates
    )


def edge_order_backfill_marker(dialect: EdgeOrderDialect) -> str:
    """The ``schema_backfills`` marker of this mechanism's backfill."""
    return f"{EDGE_ORDER_NAME_PREFIX}{edge_order_fingerprint(dialect)}"


def edge_order_derived_sql(dialect: EdgeOrderDialect, document: str) -> str:
    """SQL deriving the column's value from ``document``, for the backfill.

    The same rule the triggers apply. On PostgreSQL it calls the guarded value
    function, since the rule cannot be a plain expression there: the cast
    raises on text that is not JSON.
    """
    if dialect.backend_type == "postgres":
        (value,) = [
            obj.name
            for obj in edge_order_mechanism(dialect)
            if obj.kind == "function" and obj.role == "value"
        ]
        return f"{value}({document})"
    return _string_stamp_sql(dialect, document)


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


def edge_order_stamp_select(backend_type: str) -> str:
    """The column as the read selects it, so Python receives what was ordered.

    PostgreSQL's text is always UTF-8 that the driver decodes. SQLite's may
    hold a lone surrogate's three-byte encoding, which its driver refuses to
    decode as text, so it is selected as the BLOB of its bytes.
    """
    if backend_type == "postgres":
        return EDGE_ORDER_COLUMN
    return f"CAST({EDGE_ORDER_COLUMN} AS BLOB)"


def edge_order_stamp_from_column(backend_type: str, value: Any) -> Optional[str]:
    """The stamp :func:`edge_order_stamp_select` read, as a string, or None.

    SQLite's bytes are decoded with ``surrogatepass``, which turns a lone
    surrogate's encoding into that code point and back without loss.
    """
    if value is None or backend_type == "postgres":
        return value
    return bytes(value).decode("utf-8", "surrogatepass")


def edge_order_stamp_placeholder(backend_type: str) -> str:
    """The placeholder a stamp is compared through in the read's predicate."""
    if backend_type == "postgres":
        return "?"
    return "CAST(? AS TEXT)"


def edge_order_stamp_value(backend_type: str, stamp: str) -> Any:
    """``stamp`` as it is bound to :func:`edge_order_stamp_placeholder`.

    SQLite gets its bytes, which the placeholder's cast makes TEXT holding
    exactly those bytes, embedded NUL and surrogate encodings included, so it
    compares as the column's own value does.
    """
    if backend_type == "postgres":
        return stamp
    return stamp.encode("utf-8", "surrogatepass")


__all__ = [
    "EDGE_ORDER_BACKFILL_BATCH",
    "EDGE_ORDER_COLUMN",
    "EDGE_ORDER_INDEX",
    "EDGE_ORDER_MECHANISM_LOCK",
    "EDGE_ORDER_NAME_PREFIX",
    "EDGE_ORDER_PROPERTY",
    "EDGE_TABLE",
    "EdgeOrderDialect",
    "EdgeOrderObject",
    "SQLITE_JSON5_VERSION",
    "edge_order_backfill_marker",
    "edge_order_by_sql",
    "edge_order_derived_sql",
    "edge_order_fingerprint",
    "edge_order_index_columns",
    "edge_order_mechanism",
    "edge_order_stamp_from_column",
    "edge_order_stamp_placeholder",
    "edge_order_stamp_select",
    "edge_order_stamp_value",
    "edge_order_terms",
]
