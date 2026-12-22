"""Host-internal local text rooms. No provider, voice or direct-message writes.

The host supplies a private, connected database and a verified principal.
Never construct a principal from message fields. This initial service admits
only the local creator. Roster administration is a separate permission.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from kestrel_sovereign.storage.db.interface import Row, TransactionError
from kestrel_sovereign.storage.db.sqlite import SQLiteBackend


class RoomAccessDenied(PermissionError):
    """No currently authorized room grant."""


class RequestConflict(ValueError):
    """A caller attempted to change an earlier request."""


class IncompatibleRoomSchema(RuntimeError):
    """Cannot use the stored room format with this service."""


def _required(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError("Expected nonempty text without NULs")
    return value


@dataclass(frozen=True)
class Principal:
    host_id: str
    tenant_id: str
    subject_id: str

    def __post_init__(self) -> None:
        for part in self.scope:
            if _required(part) != part.strip():
                raise ValueError("Untrimmed room identity")

    @property
    def scope(self) -> tuple[str, str, str]:
        return self.host_id, self.tenant_id, self.subject_id


@dataclass(frozen=True)
class Membership:
    room_id: str
    title: str
    grant_id: str

    def __post_init__(self) -> None:
        _required(self.room_id)
        _required(self.grant_id)


@dataclass(frozen=True)
class Post:
    """Sequence gives the committed order. posted_at is for display only."""

    room_id: str
    sequence: int
    message_id: str
    author_grant_id: str
    text: str
    posted_at: str


# An interrupted legacy setup may have committed only one CREATE TABLE.
# Match its columns as well as its name in a shared host database.
_LEGACY_COLUMNS = {
    "metadata": {"info"},
    "messages": {"seq", "round", "author", "provider"},
    "rounds": {"number", "packet", "through_seq"},
    "replies": {"round", "author", "state"},
}
_ROOM_OBJECTS = {
    "room_schema",
    "room_registry",
    "room_grants",
    "room_posts",
    "room_current_grant",
}

_SCHEMA = (
    "CREATE TABLE room_schema (version INTEGER NOT NULL PRIMARY KEY)",
    """CREATE TABLE room_registry (
        room_id TEXT PRIMARY KEY NOT NULL, title TEXT NOT NULL,
        last_seq INTEGER NOT NULL DEFAULT 0 CHECK (last_seq >= 0)
    )""",
    """CREATE TABLE room_grants (
        grant_id TEXT PRIMARY KEY NOT NULL,
        room_id TEXT NOT NULL REFERENCES room_registry(room_id),
        host_id TEXT NOT NULL, tenant_id TEXT NOT NULL, subject_id TEXT NOT NULL,
        create_key TEXT, after_seq INTEGER NOT NULL CHECK (after_seq >= 0),
        through_seq INTEGER CHECK (through_seq >= after_seq),
        UNIQUE (host_id, tenant_id, subject_id, create_key),
        UNIQUE (room_id, grant_id)
    )""",
    """CREATE UNIQUE INDEX room_current_grant
       ON room_grants(room_id, host_id, tenant_id, subject_id)
       WHERE through_seq IS NULL""",
    """CREATE TABLE room_posts (
        room_id TEXT NOT NULL, sequence INTEGER NOT NULL CHECK (sequence > 0),
        message_id TEXT NOT NULL UNIQUE, author_grant_id TEXT NOT NULL,
        request_id TEXT NOT NULL, text TEXT NOT NULL, posted_at TEXT NOT NULL,
        PRIMARY KEY (room_id, sequence), UNIQUE (author_grant_id, request_id),
        FOREIGN KEY (room_id, author_grant_id) REFERENCES room_grants(room_id, grant_id)
    )""",
    "INSERT INTO room_schema VALUES (1)",
)

_MEMBERSHIPS = """
    SELECT g.room_id, r.title, g.grant_id, g.after_seq, g.through_seq
    FROM room_grants g JOIN room_registry r ON r.room_id = g.room_id
    WHERE g.host_id = ? AND g.tenant_id = ? AND g.subject_id = ?
"""
_POSTS = """
    SELECT room_id, sequence, message_id, author_grant_id, text, posted_at
    FROM room_posts WHERE room_id = ?
"""


@dataclass(frozen=True)
class LocalRooms:
    database: SQLiteBackend
    principal: Principal

    async def _schema_present(self) -> bool:
        candidates = tuple(_ROOM_OBJECTS.union(_LEGACY_COLUMNS))
        placeholders = ", ".join("?" for _ in candidates)
        objects = await self.database.fetch_all(
            f"SELECT lower(name) FROM sqlite_master WHERE lower(name) IN ({placeholders})",
            candidates,
        )
        names = {name for (name,) in objects}
        for table in names.intersection(_LEGACY_COLUMNS):
            columns = await self.database.fetch_all(
                "SELECT lower(name) FROM pragma_table_info(?)", (table,)
            )
            if _LEGACY_COLUMNS[table] <= {name for (name,) in columns}:
                raise IncompatibleRoomSchema(
                    "Legacy room schema requires explicit migration"
                )
        owned = names.intersection(_ROOM_OBJECTS)
        if not owned:
            return False
        if owned != _ROOM_OBJECTS:
            raise IncompatibleRoomSchema("Incomplete room schema")
        if await self.database.fetch_all("SELECT version FROM room_schema") != [(1,)]:
            raise IncompatibleRoomSchema("Unsupported room schema")
        return True

    @asynccontextmanager
    async def _transaction(self, *, allow_empty: bool = False) -> AsyncIterator[bool]:
        db = self.database
        if db.owns_open_transaction:
            raise RuntimeError("Room operations must own their transaction")
        if db.connected_file_identity is None:
            raise RuntimeError("Rooms require a connected file-backed host database")
        db.assert_connected_file_still_valid()
        # Take the writer slot before checking schema, membership or retry keys.
        # The backend commits the outer transaction before the caller gets a result.
        try:
            async with db.transaction(immediate=True):
                installed = await self._schema_present()
                if not installed and not allow_empty:
                    raise RoomAccessDenied("No active room membership")
                yield installed
        except TransactionError as error:
            # SQLiteBackend wraps domain exceptions after rolling back.
            cause = error.__cause__
            if isinstance(
                cause, (RoomAccessDenied, RequestConflict, IncompatibleRoomSchema)
            ):
                raise cause from None
            raise

    @staticmethod
    def _membership(row: Row | None) -> Membership:
        if row is None or row[4] is not None:
            raise RoomAccessDenied("No active room membership")
        return Membership(*row[:3])

    async def _current(self, room_id: str) -> tuple[Membership, int]:
        row = await self.database.fetch_one(
            _MEMBERSHIPS + " AND g.room_id = ? AND g.through_seq IS NULL",
            (*self.principal.scope, room_id),
        )
        return self._membership(row), row[3]

    async def _authorize(self, room: Membership) -> int:
        current, after = await self._current(room.room_id)
        if current.grant_id != room.grant_id:
            raise RoomAccessDenied("Stale room membership")
        return after

    async def create(self, title: str, *, request_id: str) -> Membership:
        """Atomically create one local room and its creator's membership."""
        _required(title)
        params = (*self.principal.scope, _required(request_id))
        async with self._transaction(allow_empty=True) as installed:
            if not installed:
                for statement in _SCHEMA:
                    await self.database.execute(statement)
            prior = await self.database.fetch_one(
                _MEMBERSHIPS + " AND g.create_key = ?", params
            )
            if prior is not None:
                room = self._membership(prior)
                if room.title != title:
                    raise RequestConflict("Conflicting room creation request")
                return room
            room = Membership(str(uuid4()), title, str(uuid4()))
            await self.database.execute(
                "INSERT INTO room_registry(room_id, title) VALUES (?, ?)",
                (room.room_id, title),
            )
            await self.database.execute(
                """INSERT INTO room_grants
                   (grant_id, room_id, host_id, tenant_id, subject_id, create_key, after_seq)
                   VALUES (?, ?, ?, ?, ?, ?, 0)""",
                (room.grant_id, room.room_id, *params),
            )
            return room

    async def list_rooms(self) -> list[Membership]:
        async with self._transaction(allow_empty=True) as installed:
            if not installed:
                return []
            rows = await self.database.fetch_all(
                _MEMBERSHIPS + " AND g.through_seq IS NULL ORDER BY g.room_id",
                self.principal.scope,
            )
            return [self._membership(row) for row in rows]

    async def open(self, room_id: str) -> Membership:
        _required(room_id)
        async with self._transaction():
            room, _ = await self._current(room_id)
            return room

    async def post(self, room: Membership, text: str, *, request_id: str) -> Post:
        """Publish a local human message. Private reviews never use this path."""
        _required(text)
        _required(request_id)
        async with self._transaction():
            await self._authorize(room)
            prior = await self.database.fetch_one(
                _POSTS + " AND author_grant_id = ? AND request_id = ?",
                (room.room_id, room.grant_id, request_id),
            )
            if prior is not None:
                existing = Post(*prior)
                if existing.text != text:
                    raise RequestConflict("Conflicting post request")
                return existing
            head = await self.database.fetch_one(
                "SELECT last_seq FROM room_registry WHERE room_id = ?", (room.room_id,)
            )
            post = Post(
                room.room_id,
                head[0] + 1,
                str(uuid4()),
                room.grant_id,
                text,
                datetime.now(UTC).isoformat(),
            )
            await self.database.execute(
                "UPDATE room_registry SET last_seq = ? WHERE room_id = ?",
                (post.sequence, post.room_id),
            )
            await self.database.execute(
                """INSERT INTO room_posts
                   (room_id, sequence, message_id, author_grant_id, request_id, text, posted_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    post.room_id,
                    post.sequence,
                    post.message_id,
                    post.author_grant_id,
                    request_id,
                    post.text,
                    post.posted_at,
                ),
            )
            return post

    async def read(self, room: Membership, *, after: int, limit: int) -> list[Post]:
        if (
            type(after) is not int
            or not 0 <= after < 2**63
            or type(limit) is not int
            or not 1 <= limit < 2**63
        ):
            raise ValueError("Expected a nonnegative cursor and positive page size")
        async with self._transaction():
            start = await self._authorize(room)
            rows = await self.database.fetch_all(
                _POSTS + " AND sequence > ? ORDER BY sequence LIMIT ?",
                (room.room_id, max(after, start), limit),
            )
            return [Post(*row) for row in rows]
