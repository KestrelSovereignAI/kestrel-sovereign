"""Online-backup behaviour for AsyncStorage.create_backup_blob (F266).

create_backup_blob must NOT close the live DB connection. It should snapshot the
running database with SQLite's online backup API and tar+gzip that copy off the
event loop, so concurrent reads/writes keep working during the backup.
"""
import asyncio

import pytest

from kestrel_sovereign.storage import AsyncStorage

TEST_AGENT_ID = "did:pkh:eip155:1:0xabcabcabcabcabcabcabcabcabcabcabcabcabca"


@pytest.fixture(autouse=True)
def data_key(monkeypatch):
    from kestrel_sovereign.llm import embedding_service
    from kestrel_sovereign.storage.db import sqlite

    monkeypatch.setenv("KESTREL_DATA_KEY", "test-backup-blob-key")
    # Backup/restore semantics do not test provider routing or the one-second
    # native worker deadline. Own finite fixture cleanup without constructing
    # an unrelated ambient LLM service; production and deadline tests are unchanged.
    monkeypatch.setenv("KESTREL_DISABLE_CONVERSATION_EMBEDDINGS", "true")
    monkeypatch.setattr(sqlite, "AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S", 10.0)

    def refuse_unrelated_provider(*_args, **_kwargs):
        pytest.fail("backup/restore fixtures must not resolve a provider service")

    # A cost/ownership refusal, not a fake provider response or embedding ACK.
    monkeypatch.setattr(
        embedding_service, "get_provider_embedding_service", refuse_unrelated_provider
    )


async def _storage(tmp_path, name="kestrel.db"):
    storage = AsyncStorage(str(tmp_path / name), agent_id=TEST_AGENT_ID)
    await storage.initialize()
    return storage


@pytest.mark.asyncio
async def test_connection_stays_open_and_usable_during_and_after_backup(tmp_path):
    storage = await _storage(tmp_path)
    try:
        await storage.add_conversation("user", "hello before backup")

        # Kick off the backup and a concurrent write at the same time. If the
        # implementation closed the live connection (the old behaviour), the
        # concurrent write would fail because the DB is gone.
        blob, _ = await asyncio.gather(
            storage.create_backup_blob(),
            storage.add_conversation("assistant", "written during backup"),
        )

        assert isinstance(blob, (bytes, bytearray)) and len(blob) > 0

        # The connection must be usable *immediately* after — no reopen window.
        history = await storage.get_conversation_history(limit=10)
        contents = [m.get("content") for m in history]
        assert "hello before backup" in contents
        assert "written during backup" in contents
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_backup_blob_restores_into_fresh_storage(tmp_path):
    source = await _storage(tmp_path, name="source.db")
    try:
        await source.add_conversation("user", "restore me please")
        blob = await source.create_backup_blob()
    finally:
        await source.close()

    target = await _storage(tmp_path, name="target.db")
    try:
        stats = await target.restore_from_backup_blob(blob)
        assert stats["messages_restored"] >= 1
        contents = [
            m.get("content") for m in await target.get_conversation_history(limit=10)
        ]
        assert "restore me please" in contents
    finally:
        await target.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("close_delay", [0, 1.1], ids=["immediate-close", "delayed-close"])
async def test_restore_coerces_text_timestamps_for_postgres(
    tmp_path, monkeypatch, close_delay
):
    """#2116 regression: restore binds created_at/deleted_at that come out of the
    SQLite backup as TEXT strings. On a Postgres target these must be coerced to
    datetime, or asyncpg rejects a str for the TIMESTAMP column (_strip_tz only
    handles datetime). Capture what gets bound and assert datetimes are passed."""
    from datetime import datetime

    source = await _storage(tmp_path, name="src.db")
    native = source.db.backend._connection
    native_close = native.close
    close_entered = asyncio.Event()

    async def observed_close():
        close_entered.set()
        try:
            await asyncio.sleep(close_delay)
        finally:
            # The actual accepted closer still retires its worker if the
            # caller's observation deadline cancels this delay.
            await native_close()

    monkeypatch.setattr(native, "close", observed_close)
    try:
        await source.add_conversation("user", "ts row")
        blob = await source.create_backup_blob()
    finally:
        try:
            await source.close()
        finally:
            from kestrel_sovereign._async_ownership import await_owned_task
            from kestrel_sovereign.storage.db.sqlite import _wait_for_aiosqlite_worker_shutdown

            for retained in tuple(source.db.backend._retired_connection_closes.values()):
                await await_owned_task(retained.close_task)
            if not close_entered.is_set():
                await native_close()
            await _wait_for_aiosqlite_worker_shutdown(native, timeout_s=10.0)

    target = await _storage(tmp_path, name="tgt.db")
    bound = []
    # Hooked at the backend, which the restore reaches inside or outside a
    # transaction.
    real_execute = target.db.backend.execute

    async def _spy(query, params=()):
        if "INSERT INTO conversation_history" in query and "created_at" in query:
            bound.append(params)
        return await real_execute(query, params)

    try:
        # Force the Postgres coercion branch on an otherwise-SQLite target.
        monkeypatch.setattr(type(target), "backend_type",
                            property(lambda self: "postgres"))
        monkeypatch.setattr(target.db.backend, "execute", _spy)
        await target.restore_from_backup_blob(blob)
    finally:
        await target.close()

    assert bound, "no conversation_history INSERT captured"
    # (agent_id, role, content, model, provider, meta, session_id, created_at,
    # deleted_at) — session_id joined the restore INSERT in #2958.
    created_at = bound[0][7]
    assert isinstance(created_at, datetime), f"created_at bound as {type(created_at)}"


@pytest.mark.asyncio
async def test_restore_preserves_created_at_on_sqlite(tmp_path):
    """SQLite target: the string timestamp is preserved verbatim (faithful
    restore, #F265) — the PG coercion must not alter the SQLite path."""
    source = await _storage(tmp_path, name="src2.db")
    try:
        await source.add_conversation("user", "faithful ts")
        row = await source.db.fetchone(
            "SELECT created_at FROM conversation_history LIMIT 1"
        )
        original_created_at = row[0]
        blob = await source.create_backup_blob()
    finally:
        await source.close()

    target = await _storage(tmp_path, name="tgt2.db")
    try:
        await target.restore_from_backup_blob(blob)
        row = await target.db.fetchone(
            "SELECT created_at FROM conversation_history LIMIT 1"
        )
        assert row[0] == original_created_at
    finally:
        await target.close()


@pytest.mark.asyncio
async def test_backup_runs_off_event_loop(tmp_path, monkeypatch):
    storage = await _storage(tmp_path)
    try:
        await storage.add_conversation("user", "off-loop archive")

        called = {}
        real_to_thread = asyncio.to_thread

        async def _spy(func, *args, **kwargs):
            called["hit"] = True
            return await real_to_thread(func, *args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", _spy)
        blob = await storage.create_backup_blob()
        assert called.get("hit") is True
        assert len(blob) > 0
    finally:
        await storage.close()
