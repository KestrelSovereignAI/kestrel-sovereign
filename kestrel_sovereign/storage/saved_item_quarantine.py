"""Quarantine for saved items removed as duplicates (#4532, ruling rv-4532b).

Making a saved item's identity unique (``saved_item_identity``) means extra
rows that concurrent saves created must leave ``saved_items``. They are not
deleted: each is copied verbatim into ``saved_items_duplicates`` in the same
transaction that removes it, with the id of the row that was kept and when it
moved. The copy is the stored row as it is, every column of ``saved_items``
including the stored vector, so nothing is decrypted, re-encrypted or
re-embedded.

- Keyed on the original id, so a row can be in quarantine once.
- Carries ``agent_id`` (it is one of the copied columns).
- No foreign key to the kept row: deleting the kept item later leaves its
  quarantined copies where they are.
- Nothing that recalls, searches or lists saved items reads this table.
- Nothing sweeps it. Rows leave only through ``SavedItemsStore.restore_duplicate``.

``saved_items_duplicate_moves`` records each move with its count, including a
count of zero, so the Sovereign can see that the upgrade ran and what it did.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, List, Sequence, Tuple

if TYPE_CHECKING:  # pragma: no cover
    from .async_database import AsyncDatabase

QUARANTINE_TABLE = "saved_items_duplicates"
MOVES_TABLE = "saved_items_duplicate_moves"

#: Columns the quarantine adds to the copied ``saved_items`` columns.
QUARANTINE_COLUMNS = ("kept_id", "moved_at", "moved_by")


async def saved_items_columns(db: "AsyncDatabase", table: str = "saved_items") -> List[Tuple[str, str]]:
    """``(name, declared type)`` of every column of *table*, in order."""
    if db.backend_type == "postgres":
        rows = await db.fetchall(
            "SELECT a.attname, format_type(a.atttypid, a.atttypmod) "
            "FROM pg_attribute a "
            "WHERE a.attrelid = to_regclass(?) AND a.attnum > 0 "
            "AND NOT a.attisdropped ORDER BY a.attnum",
            (table,),
        )
    else:
        rows = await db.fetchall(
            "SELECT name, type FROM pragma_table_info(?) ORDER BY cid", (table,),
        )
    return [(str(name), str(declared or "")) for name, declared in rows or []]


async def ensure_quarantine_tables(db: "AsyncDatabase") -> List[str]:
    """Create the quarantine and its move record if absent; return the copied columns.

    The quarantine mirrors every current column of ``saved_items`` with the
    same declared type and no constraints, so a row copies across unchanged.
    A column ``saved_items`` gained since the quarantine was created is added
    to it. Call inside the caller's transaction.
    """
    columns = await saved_items_columns(db)
    if not columns:
        raise RuntimeError("saved_items has no columns to mirror")
    if not await db.table_exists(QUARANTINE_TABLE):
        body = ", ".join(
            f"{name} {declared}".rstrip() for name, declared in columns
        )
        await db.execute(
            f"CREATE TABLE {QUARANTINE_TABLE} ("
            f"{body}, kept_id TEXT NOT NULL, moved_at TEXT NOT NULL, "
            "moved_by TEXT NOT NULL)",
            (),
        )
        await db.execute(
            f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{QUARANTINE_TABLE}_id "
            f"ON {QUARANTINE_TABLE}(id)",
            (),
        )
        await db.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{QUARANTINE_TABLE}_kept "
            f"ON {QUARANTINE_TABLE}(agent_id, kept_id)",
            (),
        )
    else:
        present = {name for name, _ in await saved_items_columns(db, QUARANTINE_TABLE)}
        for name, declared in columns:
            if name not in present:
                await db.execute(
                    f"ALTER TABLE {QUARANTINE_TABLE} ADD COLUMN {name} {declared}".rstrip(),
                    (),
                )
    await db.execute(
        f"CREATE TABLE IF NOT EXISTS {MOVES_TABLE} ("
        "move TEXT PRIMARY KEY, moved_count INTEGER NOT NULL, "
        "identities INTEGER NOT NULL, recorded_at TEXT NOT NULL)",
        (),
    )
    return [name for name, _ in columns]


def now_text() -> str:
    return datetime.now(timezone.utc).isoformat()


async def copy_into_quarantine(
    db: "AsyncDatabase",
    columns: Sequence[str],
    row_id: Any,
    *,
    kept_id: Any,
    moved_by: str,
    moved_at: str,
) -> int:
    """Copy one ``saved_items`` row into quarantine verbatim; return rows copied."""
    names = ", ".join(columns)
    return await db.execute(
        f"INSERT INTO {QUARANTINE_TABLE} ({names}, kept_id, moved_at, moved_by) "
        # Casts let asyncpg type parameters that only appear in a SELECT list.
        f"SELECT {names}, CAST(? AS TEXT), CAST(? AS TEXT), CAST(? AS TEXT) "
        "FROM saved_items WHERE id = ?",
        (kept_id, moved_at, moved_by, row_id),
    )
