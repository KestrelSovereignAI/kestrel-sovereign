"""Local Rooms use the host SQLite backend, including across process boundaries."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from kestrel_sovereign.rooms import (
    IncompatibleRoomSchema,
    LocalRooms,
    Principal,
    RequestConflict,
    RoomAccessDenied,
)
from kestrel_sovereign.storage.db.interface import QueryError, TransactionError
from kestrel_sovereign.storage.db.sqlite import SQLiteBackend


@asynccontextmanager
async def connected(path):
    db = SQLiteBackend(str(path))
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


@pytest.fixture
def principal():
    return Principal("sovereign", "team", "subject")


async def test_local_text_reopens_and_resumes_without_repeating_requests(
    tmp_path, principal
):
    path = tmp_path / "host.db"
    async with connected(path) as db:
        rooms = LocalRooms(db, principal)
        assert await rooms.list_rooms() == []
        room = await rooms.create("Planning", request_id="invite")
        assert await rooms.read(room, after=0, limit=1) == []
        post = await rooms.post(room, "First", request_id="send")
        assert post.sequence == 1
        assert post.author_grant_id == room.grant_id

    async with connected(path) as db:
        rooms = LocalRooms(db, principal)
        assert await rooms.create("Planning", request_id="invite") == room
        assert await rooms.list_rooms() == [room]
        assert await rooms.open(room.room_id) == room
        assert await rooms.post(room, "First", request_id="send") == post
        with pytest.raises(RequestConflict, match="request"):
            await rooms.create("Changed", request_id="invite")
        with pytest.raises(RequestConflict, match="request"):
            await rooms.post(room, "Changed", request_id="send")
        second = await rooms.post(room, "Second", request_id="other")
        assert second.sequence == 2
        assert second.message_id != post.message_id
        assert await rooms.read(room, after=0, limit=1) == [post]
        assert await rooms.read(room, after=post.sequence, limit=10) == [second]
        assert await rooms.read(room, after=second.sequence, limit=10) == []


async def test_two_host_connections_serialize_grants_and_posts(tmp_path, principal):
    path = tmp_path / "host.db"
    async with connected(path) as db1, connected(path) as db2:
        one, two = LocalRooms(db1, principal), LocalRooms(db2, principal)
        room, retry = await asyncio.gather(
            one.create("Chat", request_id="new"), two.create("Chat", request_id="new")
        )
        assert retry == room
        first, repeat = await asyncio.gather(
            one.post(room, "a", request_id="a"), two.post(room, "a", request_id="a")
        )
        assert first == repeat
        posts = await asyncio.gather(
            one.post(room, "b", request_id="b"), two.post(room, "c", request_id="c")
        )
        history = await two.read(room, after=0, limit=10)
        assert [p.sequence for p in history] == [1, 2, 3]
        assert history[0] == first
        assert set(history[1:]) == set(posts)


@pytest.mark.parametrize("field", ["host_id", "tenant_id", "subject_id"])
async def test_scope_is_required_even_for_a_known_request_and_grant(
    tmp_path, principal, field
):
    async with connected(tmp_path / "host.db") as db:
        owner = LocalRooms(db, principal)
        room = await owner.create("Private", request_id="create")
        await owner.post(room, "private", request_id="key")
        outsider = LocalRooms(db, replace(principal, **{field: "other"}))
        assert await outsider.list_rooms() == []
        with pytest.raises(RoomAccessDenied):
            await outsider.open(room.room_id)
        with pytest.raises(RoomAccessDenied):
            await outsider.read(room, after=0, limit=10)
        with pytest.raises(RoomAccessDenied):
            await outsider.post(room, "private", request_id="key")
        other = await outsider.create("Private", request_id="create")
        assert room != other
        with pytest.raises(RoomAccessDenied):
            await owner.read(replace(room, grant_id=other.grant_id), after=0, limit=10)


async def test_closed_grant_cannot_be_replayed_or_reused_after_rejoin(
    tmp_path, principal
):
    async with connected(tmp_path / "host.db") as db:
        rooms = LocalRooms(db, principal)
        room = await rooms.create("Demo", request_id="create")
        await rooms.post(room, "before", request_id="key")
        # Model the roster service closing this interval and granting a new one.
        await db.execute(
            "UPDATE room_grants SET through_seq = 1 WHERE grant_id = ?",
            (room.grant_id,),
        )
        assert await rooms.list_rooms() == []
        with pytest.raises(RoomAccessDenied):
            await rooms.open(room.room_id)
        await db.execute(
            """INSERT INTO room_grants(grant_id, room_id, host_id, tenant_id, subject_id, after_seq)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                "new",
                room.room_id,
                principal.host_id,
                principal.tenant_id,
                principal.subject_id,
                1,
            ),
        )
        with pytest.raises(RoomAccessDenied):
            await rooms.create("Demo", request_id="create")
        with pytest.raises(RoomAccessDenied):
            await rooms.post(room, "before", request_id="key")
        with pytest.raises(RoomAccessDenied):
            await rooms.read(room, after=0, limit=10)
        current = await rooms.open(room.room_id)
        assert current.grant_id == "new"
        after = await rooms.post(current, "after", request_id="key")
        assert await rooms.read(current, after=0, limit=10) == [after]


async def test_unknown_schema_and_outer_transaction_refuse_writes(tmp_path, principal):
    async with connected(tmp_path / "host.db") as db:
        rooms = LocalRooms(db, principal)
        async with db.transaction():
            with pytest.raises(RuntimeError, match="transaction"):
                await rooms.create("Uncommitted", request_id="key")
        await db.execute("CREATE TABLE room_schema (version INTEGER)")
        await db.execute("INSERT INTO room_schema VALUES (25)")
        with pytest.raises(RuntimeError, match="schema"):
            await rooms.create("Future", request_id="key")
        assert (
            await db.fetch_one(
                "SELECT name FROM sqlite_master WHERE name='room_grants'"
            )
            is None
        )


async def test_invalid_inputs_never_change_the_feed(tmp_path, principal):
    async with connected(tmp_path / "host.db") as db:
        rooms = LocalRooms(db, principal)
        with pytest.raises(ValueError):
            replace(principal, subject_id=" ")
        with pytest.raises(ValueError):
            await rooms.create("", request_id="missing")
        room = await rooms.create("Local", request_id="new")
        with pytest.raises(ValueError):
            await rooms.post(room, "   ", request_id="empty")
        with pytest.raises(ValueError):
            await rooms.post(room, "a", request_id="\x00")
        for cursor, size in ((-1, 1), (False, 5), (0, 0), (0, -1)):
            with pytest.raises(ValueError):
                await rooms.read(room, after=cursor, limit=size)
        assert await rooms.read(room, after=0, limit=1) == []


async def test_refuses_unversioned_legacy_room_and_leaves_it_untouched(
    tmp_path, principal
):
    async with connected(tmp_path / "room.db") as db:
        for statement in (
            "CREATE TABLE metadata (info TEXT NOT NULL)",
            "CREATE TABLE messages (seq INTEGER PRIMARY KEY)",
            "CREATE TABLE rounds (number INTEGER PRIMARY KEY)",
            "CREATE TABLE replies (round INTEGER, author TEXT)",
        ):
            await db.execute(statement)
        await db.execute("INSERT INTO metadata VALUES ('legacy')")
        with pytest.raises(RuntimeError, match="schema"):
            await LocalRooms(db, principal).list_rooms()
        assert await db.fetch_all("SELECT * FROM metadata") == [("legacy",)]
        assert (
            await db.fetch_one(
                "SELECT name FROM sqlite_master WHERE name='room_schema'"
            )
            is None
        )


async def test_rejects_transient_backend_and_invalid_room_identifiers(
    tmp_path, principal
):
    async with connected(":memory:") as db:
        with pytest.raises(RuntimeError, match="file-backed"):
            await LocalRooms(db, principal).list_rooms()
    async with connected(tmp_path / "host.db") as db:
        rooms = LocalRooms(db, principal)
        with pytest.raises(ValueError, match="nonempty"):
            await rooms.open(" ")
        with pytest.raises(RoomAccessDenied, match="membership"):
            await rooms.open("missing")
        room = await rooms.create("Example", request_id="first")
        with pytest.raises(ValueError):
            await rooms.read(room, after=2**63, limit=1)


async def test_failed_insert_rolls_back_cursor_and_retry_key(tmp_path, principal):
    async with connected(tmp_path / "host.db") as db:
        rooms = LocalRooms(db, principal)
        room = await rooms.create("Test", request_id="create")
        await db.execute(
            """CREATE TRIGGER reject_post BEFORE INSERT ON room_posts
               BEGIN SELECT RAISE(ABORT, 'rejected post'); END"""
        )
        with pytest.raises(TransactionError, match="rejected post"):
            await rooms.post(room, "test", request_id="post")
        assert await rooms.read(room, after=0, limit=10) == []
        await db.execute("DROP TRIGGER reject_post")
        saved = await rooms.post(room, "test", request_id="post")
        assert saved.sequence == 1
        assert await rooms.read(room, after=0, limit=10) == [saved]


async def test_version_change_invalidates_connected_service_before_post(
    tmp_path, principal
):
    async with connected(tmp_path / "host.db") as db:
        rooms = LocalRooms(db, principal)
        room = await rooms.create("Chat", request_id="start")
        await db.execute("UPDATE room_schema SET version = 2")
        with pytest.raises(RuntimeError, match="Unsupported room schema"):
            await rooms.post(room, "never", request_id="key")
        assert await db.fetch_all("SELECT last_seq FROM room_registry") == [(0,)]
        assert await db.fetch_all("SELECT * FROM room_posts") == []


async def test_second_member_sees_only_messages_after_its_admission(
    tmp_path, principal
):
    async with connected(tmp_path / "host.db") as db:
        first = LocalRooms(db, principal)
        second = LocalRooms(db, replace(principal, subject_id="second"))
        room = await first.create("Chat", request_id="start")
        earlier = await first.post(room, "earlier", request_id="a")
        add_member = """INSERT INTO room_grants
            (grant_id, room_id, host_id, tenant_id, subject_id, after_seq)
            VALUES (?, ?, ?, ?, ?, ?)"""
        boundary = (room.room_id, *second.principal.scope, earlier.sequence)
        await db.execute(add_member, ("grant", *boundary))
        with pytest.raises(QueryError, match="UNIQUE"):
            await db.execute(add_member, ("duplicate", *boundary))
        member = await second.open(room.room_id)
        later = await first.post(room, "later", request_id="b")
        reply = await second.post(member, "reply", request_id="b")
        assert reply.author_grant_id == member.grant_id
        assert await second.read(member, after=0, limit=10) == [later, reply]
        assert await first.read(room, after=0, limit=10) == [earlier, later, reply]


@pytest.mark.parametrize(
    "table",
    [
        "metadata (info TEXT NOT NULL)",
        "messages (seq INTEGER PRIMARY KEY, round INTEGER, author TEXT, provider TEXT)",
        "rounds (number INTEGER PRIMARY KEY, packet TEXT, through_seq INTEGER)",
        "replies (round INTEGER, author TEXT, state TEXT)",
    ],
)
async def test_partial_legacy_schema_is_never_bootstrapped(tmp_path, principal, table):
    async with connected(tmp_path / "interrupted.db") as db:
        await db.execute(f"CREATE TABLE {table}")
        before = await db.fetch_all("SELECT sql FROM sqlite_master ORDER BY name")
        with pytest.raises(IncompatibleRoomSchema, match="Legacy room schema"):
            await LocalRooms(db, principal).create("New", request_id="start")
        assert (
            await db.fetch_all("SELECT sql FROM sqlite_master ORDER BY name") == before
        )


async def test_unrelated_host_tables_do_not_signal_a_legacy_room(tmp_path, principal):
    async with connected(tmp_path / "host.db") as db:
        await db.execute("CREATE TABLE messages (id INTEGER, content TEXT)")
        await db.execute("CREATE TABLE metadata (name TEXT, value TEXT)")
        rooms = LocalRooms(db, principal)
        assert await rooms.list_rooms() == []
        assert (
            await db.fetch_one(
                "SELECT name FROM sqlite_master WHERE name='room_schema'"
            )
            is None
        )
        room = await rooms.create("Local", request_id="new")
        assert await rooms.open(room.room_id) == room
