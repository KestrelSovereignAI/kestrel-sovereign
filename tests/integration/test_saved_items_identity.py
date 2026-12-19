"""A saved item's identity is unique, and a save is one transaction (#4532).

``save_item`` checked for an existing item and then INSERTed, with no
constraint behind the check, so concurrent identical saves each added a row.
Its ``commit()`` was a no-op, so the row, its vector and the profile registry
entry committed separately and a failure part way through left a partial
item. Duplicates found on upgrade move to a quarantine table rather than
being deleted (ruling rv-4532b). Runs on SQLite and on PostgreSQL (skipped
when no PostgreSQL URL is set).
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timedelta

import pytest

from kestrel_sovereign.storage import saved_items_store as store_module
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.saved_item_identity import (
    SAVED_ITEMS_IDENTITY_INDEX,
    SUPERSEDED_IDENTITY_INDEXES,
)
from kestrel_sovereign.storage.saved_item_quarantine import (
    MOVES_TABLE,
    QUARANTINE_TABLE,
)
from kestrel_sovereign.storage.saved_items_store import (
    DuplicateSavedItemError,
    SavedItemsStore,
)
from kestrel_sovereign.storage.sqla.migrations import (
    SavedItemsIdentityMigrationAborted,
    migrate_saved_items_identity_unique,
)

AGENT = "did:test:saved-items-identity"

pytestmark = [pytest.mark.asyncio, pytest.mark.dual_backend]


async def _no_core_schema(database):
    pass


@asynccontextmanager
async def _database(backend: str, tmp_path, *, core_schema: bool = True):
    """A database of the test's own: a fresh file, or a disposable schema."""
    initializer = {} if core_schema else {"schema_initializer": _no_core_schema}
    async with AsyncExitStack() as cleanup:
        if backend == "postgres":
            from tests.utils.postgres_schema import (
                disposable_postgres_schema,
                postgres_test_url,
                with_search_path,
            )

            dsn = postgres_test_url()
            if not dsn:
                pytest.skip("TEST_POSTGRES_URL, KESTREL_DATABASE_URL, or DATABASE_URL required")
            try:
                admin = await AsyncDatabase.postgres(
                    dsn, min_pool_size=1, max_pool_size=2,
                    schema_initializer=_no_core_schema,
                )
            except Exception as exc:  # pragma: no cover - environment dependent
                pytest.skip(f"PostgreSQL not available: {exc}")
            cleanup.push_async_callback(admin.close)
            schema = await cleanup.enter_async_context(
                disposable_postgres_schema(admin, "saved_items_identity")
            )
            db = await AsyncDatabase.postgres(
                with_search_path(dsn, schema), min_pool_size=1, max_pool_size=8,
                **initializer,
            )
        else:
            db = await AsyncDatabase.sqlite(str(tmp_path / "saved.db"), **initializer)
        cleanup.push_async_callback(db.close)
        yield db


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request):
    return request.param


async def _rows(db, agent_id=AGENT):
    return await db.fetchall(
        "SELECT id, name FROM saved_items WHERE agent_id = ? ORDER BY id", (agent_id,),
    )


async def test_concurrent_identical_saves_produce_one_row(backend, tmp_path):
    async with _database(backend, tmp_path) as db:
        store = SavedItemsStore(db, agent_id=AGENT)
        saves = 6
        # Every save passes the duplicate check before any of them INSERTs:
        # the window the check-then-insert left open.
        barrier = asyncio.Barrier(saves)
        original = store._find_duplicate
        first_calls = 0

        async def find_then_wait(**kwargs):
            nonlocal first_calls
            found = await original(**kwargs)
            if first_calls < saves:
                first_calls += 1
                await barrier.wait()
            return found

        store._find_duplicate = find_then_wait

        items = await asyncio.gather(*(
            store.save_item(
                item_type="stash",
                name=f"copy {n}",
                content="the same content",
                compute_embedding=False,
            )
            for n in range(saves)
        ))

        rows = await _rows(db)
        assert len(rows) == 1, f"{len(rows)} rows for one item"
        assert {item.id for item in items} == {rows[0][0]}


async def test_a_new_save_of_an_existing_item_updates_it(backend, tmp_path):
    async with _database(backend, tmp_path) as db:
        store = SavedItemsStore(db, agent_id=AGENT)
        first = await store.save_item(
            item_type="stash", name="first", content="same", compute_embedding=False,
        )
        second = await store.save_item(
            item_type="stash", name="second", content="same", compute_embedding=False,
        )
        assert second.id == first.id
        assert await _rows(db) == [(first.id, "second")]


async def test_items_that_differ_only_in_null_versus_empty_stay_apart(backend, tmp_path):
    async with _database(backend, tmp_path) as db:
        store = SavedItemsStore(db, agent_id=AGENT)
        a = await store.save_item(
            item_type="stash", name="a", content="same", source_ref=None,
            compute_embedding=False,
        )
        b = await store.save_item(
            item_type="stash", name="b", content="same", source_ref="",
            compute_embedding=False,
        )
        other_agent = await SavedItemsStore(db, agent_id=AGENT + ":other").save_item(
            item_type="stash", name="c", content="same", compute_embedding=False,
        )
        assert len({a.id, b.id, other_agent.id}) == 3


async def test_deduplicate_false_refuses_a_second_row(backend, tmp_path):
    async with _database(backend, tmp_path) as db:
        store = SavedItemsStore(db, agent_id=AGENT)
        first = await store.save_item(
            item_type="stash", name="first", content="same", compute_embedding=False,
        )
        with pytest.raises(DuplicateSavedItemError) as raised:
            await store.save_item(
                item_type="stash", name="second", content="same",
                compute_embedding=False, deduplicate=False,
            )
        assert raised.value.item_id == first.id
        assert await _rows(db) == [(first.id, "first")]


class _FakeEmbeddings:
    async def aembed(self, text):
        return [0.25, 0.5, 0.75]


async def test_a_conflicting_row_deleted_before_the_lookup_is_retried(backend, tmp_path):
    """The row the INSERT conflicted with is gone by the lookup: insert again."""
    async with _database(backend, tmp_path) as db:
        store = SavedItemsStore(db, agent_id=AGENT)
        gone = await store.save_item(
            item_type="stash", name="gone", content="same", compute_embedding=False,
        )
        original = store._find_duplicate
        calls = 0

        async def lookup(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return None  # the pre-check misses it, as in a race
            if calls == 2:
                await db.execute("DELETE FROM saved_items WHERE id = ?", (gone.id,))
            return await original(**kwargs)

        store._find_duplicate = lookup

        item = await store.save_item(
            item_type="stash", name="fresh", content="same", compute_embedding=False,
        )

        assert item.id != gone.id
        assert await _rows(db) == [(item.id, "fresh")]


async def test_a_failure_after_the_insert_leaves_no_row(backend, tmp_path, monkeypatch):
    async with _database(backend, tmp_path) as db:
        store = SavedItemsStore(db, agent_id=AGENT)
        monkeypatch.setattr(store, "_get_embedding_service", lambda: _FakeEmbeddings())

        async def no_ddl(*args, **kwargs):
            return None

        async def vector_write_crashes(*args, **kwargs):
            raise RuntimeError("crashed after the INSERT")

        monkeypatch.setattr(store_module, "ensure_embedding_vec_column", no_ddl)
        monkeypatch.setattr(store, "_write_embedding_vec", vector_write_crashes)

        with pytest.raises(Exception, match="crashed after the INSERT"):
            await store.save_item(item_type="stash", name="partial", content="body")

        assert await _rows(db) == []


async def test_a_tolerated_vector_failure_still_commits_the_row(backend, tmp_path, monkeypatch):
    """The vector write's own failures stay non-fatal inside the transaction.

    On PostgreSQL a failed statement aborts the transaction it runs in, so
    each tolerated statement needs a savepoint of its own.
    """
    async with _database(backend, tmp_path) as db:
        # The first UPDATE names a column that is not there and fails; the
        # store then retries the vector alone, as it does on a database
        # the #1477 migration has not reached.
        if await db.column_exists("saved_items", "embedding_profile_id"):
            await db.execute("DROP INDEX IF EXISTS idx_saved_items_embedding_profile_id")
            await db.execute("ALTER TABLE saved_items DROP COLUMN embedding_profile_id")
        store = SavedItemsStore(db, agent_id=AGENT)
        monkeypatch.setattr(store, "_get_embedding_service", lambda: _FakeEmbeddings())

        async def no_ddl(*args, **kwargs):
            return None

        monkeypatch.setattr(store_module, "ensure_embedding_vec_column", no_ddl)

        item = await store.save_item(item_type="stash", name="kept", content="body")

        assert await _rows(db) == [(item.id, "kept")]


_TABLE = """CREATE TABLE saved_items (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    item_type TEXT NOT NULL,
    name TEXT NOT NULL,
    summary TEXT,
    content TEXT NOT NULL,
    content_hash TEXT,
    ipfs_cid TEXT,
    source_type TEXT,
    source_ref TEXT,
    schema_id TEXT,
    tags TEXT,
    metadata TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)"""


async def _seed(db, rows, *, content="body"):
    base = datetime(2026, 12, 1, 12, 0)
    for row in rows:
        row_id, agent, item_type, content_hash, schema_id, source_type, source_ref, minutes = row[:8]
        body = row[8] if len(row) > 8 else content
        value = base + timedelta(minutes=minutes)
        stamp = value if db.backend_type == "postgres" else value.isoformat()
        await db.execute(
            "INSERT INTO saved_items (id, agent_id, item_type, name, content, "
            "content_hash, schema_id, source_type, source_ref, tags, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (row_id, agent, item_type, row_id, body, content_hash, schema_id,
             source_type, source_ref, f'["{row_id}"]', stamp),
        )


async def test_the_migration_quarantines_duplicates_then_enforces_the_identity(backend, tmp_path):
    async with _database(backend, tmp_path, core_schema=False) as db:
        await db.execute(_TABLE)
        await _seed(db, [
            # One item saved three times: the oldest stays live.
            ("dup-b", AGENT, "stash", "h1", None, None, None, 5),
            ("dup-a", AGENT, "stash", "h1", None, None, None, 0),
            ("dup-c", AGENT, "stash", "h1", None, None, None, 9),
            # Same content, different source reference: another item.
            ("ref", AGENT, "stash", "h1", None, "web", "https://example.test/a", 1),
            # NULL and '' are different identities.
            ("empty-1", AGENT, "stash", "h1", "", None, None, 2),
            ("empty-2", AGENT, "stash", "h1", "", None, None, 3),
            # Another agent's copy is its own.
            ("other", AGENT + ":other", "stash", "h1", None, None, None, 0),
            # Rows without a hash are outside the constraint.
            ("nohash-1", AGENT, "stash", None, None, None, None, 0),
            ("nohash-2", AGENT, "stash", None, None, None, None, 0),
        ])
        before = {
            row[0]: row
            for row in await db.fetchall("SELECT * FROM saved_items", ())
        }

        assert await migrate_saved_items_identity_unique(db) == 3

        remaining = {row[0] for row in await db.fetchall("SELECT id FROM saved_items", ())}
        assert remaining == {"dup-a", "ref", "empty-1", "other", "nohash-1", "nohash-2"}
        # Moved, not deleted: every column copied as stored, naming the kept row.
        width = len(next(iter(before.values())))
        quarantined = await db.fetchall(
            f"SELECT * FROM {QUARANTINE_TABLE} ORDER BY id", (),
        )
        assert {row[0] for row in quarantined} == {"dup-b", "dup-c", "empty-2"}
        for row in quarantined:
            assert tuple(row[:width]) == tuple(before[row[0]])
        kept = dict(await db.fetchall(f"SELECT id, kept_id FROM {QUARANTINE_TABLE}", ()))
        assert kept == {"dup-b": "dup-a", "dup-c": "dup-a", "empty-2": "empty-1"}
        assert await db.fetchall(
            f"SELECT moved_count, identities FROM {MOVES_TABLE}", (),
        ) == [(3, 2)]
        assert (await db.fetchval(f"SELECT move FROM {MOVES_TABLE}", ())).startswith(
            "migrate_saved_items_identity_unique@"
        )
        assert await db._index_exists(SAVED_ITEMS_IDENTITY_INDEX, "saved_items")

        # Idempotent.
        assert await migrate_saved_items_identity_unique(db) == 0
        assert await db.fetchval(f"SELECT COUNT(*) FROM {QUARANTINE_TABLE}", ()) == 3

        # The database now refuses a second row for the same item.
        inserted = await db.execute(
            "INSERT INTO saved_items (id, agent_id, item_type, name, content, "
            "content_hash) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            ("dup-d", AGENT, "stash", "dup-d", "body", "h1"),
        )
        assert inserted == 0


async def test_a_migration_with_nothing_to_move_still_records_it(backend, tmp_path):
    async with _database(backend, tmp_path, core_schema=False) as db:
        await db.execute(_TABLE)
        await _seed(db, [("only", AGENT, "stash", "h1", None, None, None, 0)])

        assert await migrate_saved_items_identity_unique(db) == 0

        assert await db.fetchall(
            f"SELECT moved_count, identities FROM {MOVES_TABLE}", (),
        ) == [(0, 0)]
        assert await db.fetchval(f"SELECT COUNT(*) FROM {QUARANTINE_TABLE}", ()) == 0


async def test_rows_whose_content_differs_under_one_hash_abort_the_migration(backend, tmp_path):
    """A content hash that does not describe the content (an imported row) is
    not grounds to move a row: nothing moves and no index is created."""
    async with _database(backend, tmp_path, core_schema=False) as db:
        await db.execute(_TABLE)
        await _seed(db, [
            ("real-a", AGENT, "stash", "h1", None, None, None, 0),
            ("real-b", AGENT, "stash", "h1", None, None, None, 1),
            ("forged", AGENT, "excerpt", "h2", None, None, None, 0, "one body"),
            ("forged-2", AGENT, "excerpt", "h2", None, None, None, 1, "another body"),
        ])

        # Raised inside the migration's transaction, so it arrives wrapped.
        with pytest.raises(Exception, match="different content") as raised:
            await migrate_saved_items_identity_unique(db)
        assert any(
            isinstance(error, SavedItemsIdentityMigrationAborted)
            for error in _chain(raised.value)
        )

        assert await db.fetchval("SELECT COUNT(*) FROM saved_items", ()) == 4
        assert not await db._index_exists(SAVED_ITEMS_IDENTITY_INDEX, "saved_items")
        assert not await db.table_exists(QUARANTINE_TABLE) or await db.fetchval(
            f"SELECT COUNT(*) FROM {QUARANTINE_TABLE}", ()
        ) == 0


async def test_a_long_source_ref_does_not_stop_the_index(backend, tmp_path):
    """PostgreSQL caps a btree entry at 2704 bytes; the index digests text."""
    long_ref = ",".join(f"message-{n:06d}" for n in range(1000))  # about 15 KB
    async with _database(backend, tmp_path, core_schema=False) as db:
        await db.execute(_TABLE)
        await _seed(db, [
            ("long-a", AGENT, "excerpt", "h1", None, "conversation", long_ref, 0),
            ("long-b", AGENT, "excerpt", "h1", None, "conversation", long_ref, 1),
        ])

        assert await migrate_saved_items_identity_unique(db) == 1
        assert await db._index_exists(SAVED_ITEMS_IDENTITY_INDEX, "saved_items")


async def test_a_save_with_a_long_source_ref_succeeds(backend, tmp_path):
    long_ref = ",".join(f"message-{n:06d}" for n in range(1000))
    async with _database(backend, tmp_path) as db:
        store = SavedItemsStore(db, agent_id=AGENT)
        first = await store.save_item(
            item_type="excerpt", name="last 1000", content="body",
            source_type="conversation", source_ref=long_ref, compute_embedding=False,
        )
        again = await store.save_item(
            item_type="excerpt", name="again", content="body",
            source_type="conversation", source_ref=long_ref, compute_embedding=False,
        )
        assert again.id == first.id
        assert await _rows(db) == [(first.id, "again")]


async def test_an_earlier_build_of_the_index_is_replaced(backend, tmp_path):
    async with _database(backend, tmp_path, core_schema=False) as db:
        await db.execute(_TABLE)
        for name in SUPERSEDED_IDENTITY_INDEXES:
            await db.execute(f"CREATE INDEX {name} ON saved_items(content_hash)")

        await migrate_saved_items_identity_unique(db)

        for name in SUPERSEDED_IDENTITY_INDEXES:
            assert not await db._index_exists(name, "saved_items")


def _chain(error):
    while error is not None:
        yield error
        error = error.__cause__ or error.__context__


async def _quarantine_one(db):
    """A live item and one quarantined duplicate of it; returns their ids.

    On a full schema: the index the boot built is dropped so the two rows
    can exist, and the migration then runs again.
    """
    await db.execute(f"DROP INDEX IF EXISTS {SAVED_ITEMS_IDENTITY_INDEX}")
    await _seed(db, [
        ("old", AGENT, "stash", "h1", None, None, None, 0),
        ("new", AGENT, "stash", "h1", None, None, None, 5),
    ])
    assert await migrate_saved_items_identity_unique(db) == 1
    return "old", "new"


async def test_restoring_a_duplicate_swaps_it_with_the_live_row(backend, tmp_path):
    async with _database(backend, tmp_path) as db:
        live, quarantined = await _quarantine_one(db)
        store = SavedItemsStore(db, agent_id=AGENT)

        restored = await store.restore_duplicate(quarantined)

        assert restored.id == quarantined
        assert restored.tags == [quarantined]
        assert [row[0] for row in await _rows(db)] == [quarantined]
        swapped = await db.fetchall(
            f"SELECT id, kept_id, moved_by FROM {QUARANTINE_TABLE}", (),
        )
        assert swapped == [(live, quarantined, "restore_duplicate")]

        # And back again: no integrity error either way.
        await store.restore_duplicate(live)
        assert [row[0] for row in await _rows(db)] == [live]


async def test_restoring_with_no_live_row_is_a_plain_reinsert(backend, tmp_path):
    async with _database(backend, tmp_path) as db:
        live, quarantined = await _quarantine_one(db)
        await db.execute("DELETE FROM saved_items WHERE id = ?", (live,))
        store = SavedItemsStore(db, agent_id=AGENT)

        await store.restore_duplicate(quarantined)

        assert [row[0] for row in await _rows(db)] == [quarantined]
        assert await db.fetchval(f"SELECT COUNT(*) FROM {QUARANTINE_TABLE}", ()) == 0


async def test_another_agent_cannot_restore_a_duplicate(backend, tmp_path):
    async with _database(backend, tmp_path) as db:
        _, quarantined = await _quarantine_one(db)
        with pytest.raises(LookupError):
            await SavedItemsStore(db, agent_id=AGENT + ":other").restore_duplicate(quarantined)


async def _state(db):
    return (
        await db.fetchall("SELECT id, name FROM saved_items ORDER BY id", ()),
        await db.fetchall(f"SELECT id, kept_id FROM {QUARANTINE_TABLE} ORDER BY id", ()),
    )


async def test_a_restore_refuses_a_row_whose_id_is_already_live(backend, tmp_path):
    async with _database(backend, tmp_path) as db:
        _, quarantined = await _quarantine_one(db)
        # A different item that happens to hold the quarantined row's id.
        await db.execute(
            "INSERT INTO saved_items (id, agent_id, item_type, name, content, content_hash) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (quarantined, AGENT, "stash", "squatter", "other", "h2"),
        )
        before = await _state(db)

        with pytest.raises(ValueError, match="already has id"):
            await SavedItemsStore(db, agent_id=AGENT).restore_duplicate(quarantined)

        assert await _state(db) == before


async def test_a_restore_refuses_to_drop_data_in_a_retired_column(backend, tmp_path):
    """A column saved_items has since dropped (the legacy ``embedding``) can
    still hold a quarantined row's data; restoring would lose it."""
    async with _database(backend, tmp_path) as db:
        live, quarantined = await _quarantine_one(db)
        await db.execute(f"ALTER TABLE {QUARANTINE_TABLE} ADD COLUMN retired_bytes TEXT")
        store = SavedItemsStore(db, agent_id=AGENT)
        await db.execute(
            f"UPDATE {QUARANTINE_TABLE} SET retired_bytes = ? WHERE id = ?",
            ("legacy", quarantined),
        )
        before = await _state(db)

        with pytest.raises(ValueError, match="retired_bytes"):
            await store.restore_duplicate(quarantined)
        assert await _state(db) == before

        # With nothing in the retired column the restore goes ahead.
        await db.execute(
            f"UPDATE {QUARANTINE_TABLE} SET retired_bytes = NULL WHERE id = ?",
            (quarantined,),
        )
        await store.restore_duplicate(quarantined)
        assert [row[0] for row in await _rows(db)] == [quarantined]
        assert [row[0] for row in (await _state(db))[1]] == [live]


async def test_a_non_string_source_ref_is_refused(backend, tmp_path):
    async with _database(backend, tmp_path) as db:
        store = SavedItemsStore(db, agent_id=AGENT)
        with pytest.raises(TypeError, match="source_ref"):
            await store.save_item(
                item_type="stash", name="n", content="body",
                source_type="web", source_ref=123, compute_embedding=False,
            )
        assert await _rows(db) == []


async def test_the_move_keeps_an_update_committed_while_it_waited(backend, tmp_path):
    """A writer holding an update to a duplicate when the migration starts:
    the quarantine must hold the updated row, not the version read before the
    writer committed."""
    async with _database(backend, tmp_path, core_schema=False) as db:
        await db.execute(_TABLE)
        await _seed(db, [
            ("old", AGENT, "stash", "h1", None, None, None, 0),
            ("new", AGENT, "stash", "h1", None, None, None, 5),
        ])
        updated, release = asyncio.Event(), asyncio.Event()

        async def writer():
            async with db.transaction():
                await db.execute(
                    "UPDATE saved_items SET name = ? WHERE id = ?", ("renamed", "new"),
                )
                updated.set()
                await release.wait()

        writing = asyncio.create_task(writer())
        await asyncio.wait_for(updated.wait(), 5)
        migrating = asyncio.create_task(migrate_saved_items_identity_unique(db))
        await asyncio.sleep(0.5)
        release.set()
        await writing
        assert await asyncio.wait_for(migrating, 10) == 1

        assert await db.fetchall(
            f"SELECT id, name, kept_id FROM {QUARANTINE_TABLE}", (),
        ) == [("new", "renamed", "old")]


async def test_a_new_database_gets_the_identity_index(backend, tmp_path):
    async with _database(backend, tmp_path) as db:
        assert await db._index_exists(SAVED_ITEMS_IDENTITY_INDEX, "saved_items")


async def test_a_merge_import_keeps_the_agents_own_copy_of_an_item(backend, tmp_path, monkeypatch):
    """The packaged copy carries no vector; the agent's row stays, vector and id included."""
    from kestrel_sovereign.identity.importer import IdentityImporter

    async with _database(backend, tmp_path) as db:
        store = SavedItemsStore(db, agent_id=AGENT)
        monkeypatch.setattr(store, "_get_embedding_service", lambda: _FakeEmbeddings())
        local = await store.save_item(item_type="stash", name="local", content="same")
        vector_stored = local.embedding is not None

        importer = IdentityImporter.__new__(IdentityImporter)
        importer.db = db
        importer.stats = {}
        packaged = {
            "id": local.id,
            "item_type": "stash",
            "name": "imported",
            "content": "same",
            "content_hash": local.content_hash,
            "created_at": "2026-12-01T12:00:00+00:00",
            "updated_at": "2026-12-01T12:00:00+00:00",
        }
        await importer._import_saved_items(AGENT, [packaged, dict(packaged, id="second-copy")])

        assert await _rows(db) == [(local.id, "local")]
        assert importer.stats == {"saved_items_imported": 0, "saved_items_already_held": 2}
        if vector_stored:
            assert (await store.get_by_id(local.id)).embedding is not None
        # The packaged copies are kept, not dropped (rv-4532b).
        assert await db.fetchall(
            f"SELECT name, kept_id, moved_by FROM {QUARANTINE_TABLE} ORDER BY id", (),
        ) == [("imported", local.id, "import"), ("imported", local.id, "import")]


async def test_a_package_holding_one_item_twice_quarantines_the_second(backend, tmp_path):
    """Into an agent without the item (as after replace mode clears it): the
    first copy goes live, the second to quarantine, even when its content
    differs under the same hash. A repeat import adds nothing."""
    from kestrel_sovereign.identity.importer import IdentityImporter

    async with _database(backend, tmp_path) as db:
        importer = IdentityImporter.__new__(IdentityImporter)
        importer.db = db
        importer.stats = {}
        first = {
            "id": "pkg-1", "item_type": "stash", "name": "first",
            "content": "body", "content_hash": "h1",
        }
        package = [first, dict(first, id="pkg-2", name="second", content="other body")]

        await importer._import_saved_items(AGENT, package)

        (live_id, live_name), = await _rows(db)
        assert live_name == "first"
        assert await db.fetchall(
            f"SELECT name, content, kept_id, moved_by FROM {QUARANTINE_TABLE}", (),
        ) == [("second", "other body", live_id, "import")]
        assert importer.stats == {"saved_items_imported": 1, "saved_items_already_held": 1}

        importer.stats = {}
        await importer._import_saved_items(AGENT, package)
        assert await db.fetchval(f"SELECT COUNT(*) FROM {QUARANTINE_TABLE}", ()) == 1
        assert [name for _, name in await _rows(db)] == ["first"]

        # And it can be brought back.
        quarantined_id = await db.fetchval(f"SELECT id FROM {QUARANTINE_TABLE}", ())
        restored = await SavedItemsStore(db, agent_id=AGENT).restore_duplicate(quarantined_id)
        assert restored.content == "other body"


async def test_a_repeat_import_with_an_edited_quarantined_copy_stops(backend, tmp_path):
    """The edited copy would be neither live nor kept, so the import fails
    and changes nothing, instead of reporting the copy as quarantined."""
    from kestrel_sovereign.identity.importer import IdentityImporter

    async with _database(backend, tmp_path) as db:
        importer = IdentityImporter.__new__(IdentityImporter)
        importer.db = db
        importer.stats = {}
        first = {
            "id": "pkg-1", "item_type": "stash", "name": "first",
            "content": "body", "content_hash": "h1",
        }
        second = dict(first, id="pkg-2", name="second")
        await importer._import_saved_items(AGENT, [first, second])
        before = await _state(db)

        with pytest.raises(Exception) as raised:
            async with db.transaction():
                await importer._import_saved_items(
                    AGENT, [dict(first, name="first renamed"), dict(second, name="edited")],
                )
        assert any(
            isinstance(error, ValueError) and "different copy" in str(error)
            for error in _chain(raised.value)
        )
        assert await _state(db) == before


async def test_an_imported_item_the_agent_lacks_is_added(backend, tmp_path):
    from kestrel_sovereign.identity.importer import IdentityImporter

    async with _database(backend, tmp_path) as db:
        importer = IdentityImporter.__new__(IdentityImporter)
        importer.db = db
        importer.stats = {}
        await importer._import_saved_items(AGENT, [{
            "id": "packaged-1",
            "item_type": "stash",
            "name": "imported",
            "content": "new",
            "content_hash": "h-new",
        }])
        rows = await _rows(db)
        assert [name for _, name in rows] == ["imported"]
