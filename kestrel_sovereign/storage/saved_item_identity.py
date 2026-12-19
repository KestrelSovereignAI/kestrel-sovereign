"""The identity of a saved item, as the database enforces it (#4532).

Two saves describe the same item when they belong to the same agent and share
``item_type``, ``content_hash``, ``schema_id``, ``source_type`` and
``source_ref``. ``SavedItemsStore._find_duplicate`` has always matched on
exactly these; this module is the database's spelling of the same rule, so a
unique index can enforce it where a check-then-insert could not.

``schema_id``, ``source_type`` and ``source_ref`` are often NULL, and a unique
index treats NULLs as distinct on both SQLite and PostgreSQL (before 15's
``NULLS NOT DISTINCT``, which SQLite lacks). Each is therefore indexed as
``COALESCE(col, '')`` together with ``(col IS NULL)``: two NULLs collide, and
NULL stays distinct from ``''``, as it does in ``_find_duplicate``.

On PostgreSQL the free-text columns are indexed by their ``md5``, not their
text. A btree entry is capped at 2704 bytes there, and ``source_ref`` holds
every message id of a stash or excerpt, so a long one made the save (and the
index build) fail. ``md5(text)`` is IMMUTABLE, as an index expression must
be; the stronger ``sha256`` needs a text-to-bytea conversion that is only
STABLE. Two different values with one md5 would be treated as one identity,
which only a deliberately crafted collision produces. SQLite has no entry
size limit and indexes the text itself.

Rows with a NULL ``content_hash`` (only ever written by an import that lacked
one) are not constrained: ``save_item`` always sets it, and
``_find_duplicate`` never matches such a row either.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

#: v2: the first build of this index (never released) indexed the raw text on
#: PostgreSQL too. The migration drops that name if a test database has it.
SAVED_ITEMS_IDENTITY_INDEX = "idx_saved_items_identity_v2"
SUPERSEDED_IDENTITY_INDEXES = ("idx_saved_items_identity",)

#: Columns that are never NULL in an identity (``content_hash`` NULL rows are
#: outside the constraint altogether).
IDENTITY_REQUIRED_COLUMNS = ("agent_id", "item_type", "content_hash")

#: Columns that may be NULL, compared NULL-safely.
IDENTITY_NULLABLE_COLUMNS = ("schema_id", "source_type", "source_ref")

IDENTITY_COLUMNS = IDENTITY_REQUIRED_COLUMNS + IDENTITY_NULLABLE_COLUMNS

#: Free-text columns whose length a caller controls.
_UNBOUNDED_COLUMNS = frozenset({"item_type", "schema_id", "source_type", "source_ref"})


def _indexed(expression: str, column: str, backend_type: str) -> str:
    if backend_type == "postgres" and column in _UNBOUNDED_COLUMNS:
        return f"(md5({expression}))"
    return f"({expression})" if expression != column else column


def _index_expressions(backend_type: str) -> str:
    parts = [_indexed(column, column, backend_type) for column in IDENTITY_REQUIRED_COLUMNS]
    for column in IDENTITY_NULLABLE_COLUMNS:
        parts.append(_indexed(f"COALESCE({column}, '')", column, backend_type))
        parts.append(f"(({column} IS NULL))")
    return ", ".join(parts)


def create_identity_index_sql(backend_type: str) -> str:
    """The unique index for *backend_type* (``sqlite`` or ``postgres``)."""
    return (
        f"CREATE UNIQUE INDEX IF NOT EXISTS {SAVED_ITEMS_IDENTITY_INDEX} "
        f"ON saved_items ({_index_expressions(backend_type)})"
    )


def identity_where(values: Mapping[str, Optional[Any]]) -> Tuple[str, Tuple[Any, ...]]:
    """A ``WHERE`` body matching rows with the identity in *values*.

    NULL is matched with ``IS NULL`` rather than a bound ``? IS NULL``, which
    asyncpg cannot type.
    """
    clauses = []
    params: list[Any] = []
    for column in IDENTITY_COLUMNS:
        value = values.get(column)
        if value is None:
            clauses.append(f"{column} IS NULL")
        else:
            clauses.append(f"{column} = ?")
            params.append(value)
    return " AND ".join(clauses), tuple(params)
