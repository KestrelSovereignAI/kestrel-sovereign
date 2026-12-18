"""#4524: a backup restore is all or nothing, repeatable, and refuses bad input.

Before this, ``restore_from_backup_blob``:

* logged "skipping restoration" for input that is not a tar and returned
  ``messages_restored: 0``, which the sovereignty import reported as a
  successful restore of 0 messages; a tar without ``kestrel.db`` did the same
  without even a warning;
* wrote each row as its own autocommitted INSERT, so an error part-way left a
  partial history behind;
* had no notion of a row it had already written, so restoring the same backup
  twice doubled the history.

The atomicity and repeat cases run on SQLite and PostgreSQL: the transaction
and the "already present" comparison both go through the backend.
"""

from __future__ import annotations

import io
import tarfile
from uuid import uuid4

import pytest

from kestrel_sovereign.storage import AsyncStorage
from kestrel_sovereign.storage.async_storage import BackupRestoreError
from tests.utils.legacy_conversation_history import write_legacy_history


@pytest.fixture(autouse=True)
def _data_key(monkeypatch):
    monkeypatch.setenv("KESTREL_DATA_KEY", "test-backup-restore-key")
    monkeypatch.setenv("KESTREL_DISABLE_CONVERSATION_EMBEDDINGS", "true")


def _agent_id() -> str:
    return "did:test:restore-atomic:" + uuid4().hex


def _backup(tmp_path, agent_id, rows, *, name="kestrel.db", gzip=True) -> bytes:
    """A backup blob holding ``rows`` as ``(role, content, created_at)``."""
    source = tmp_path / f"source-{uuid4().hex}"
    source.mkdir()
    db_path = str(source / "kestrel.db")
    write_legacy_history(
        db_path,
        [(agent_id, role, content, None, None, stamp) for role, content, stamp in rows],
    )
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz" if gzip else "w") as tar:
        tar.add(db_path, arcname=name)
    return buffer.getvalue()


ROWS = [
    ("user", "first", "2026-01-02 03:04:05"),
    ("assistant", "second", "2026-01-02 03:04:06"),
    ("user", "third", "2026-01-02 03:04:07"),
    ("assistant", "fourth", "2026-01-02 03:04:08"),
]


async def _target(db_backend, tmp_path, agent_id) -> AsyncStorage:
    if db_backend is None or db_backend.backend_type == "sqlite":
        storage = AsyncStorage(
            str(tmp_path / f"target-{uuid4().hex}.db"),
            backend="sqlite",
            agent_id=agent_id,
        )
    else:
        storage = AsyncStorage(
            backend="postgres", dsn=db_backend._dsn, agent_id=agent_id
        )
    await storage.initialize()
    return storage


async def _count(storage: AsyncStorage) -> int:
    return int(
        await storage.db.fetchval(
            "SELECT COUNT(*) FROM conversation_history WHERE agent_id = ?",
            (storage.agent_id,),
        )
    )


# --- bad input is a failure, and writes nothing ----------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blob",
    [b"", b"this is not a backup", b"\x1f\x8b\x08\x00garbage-after-a-gzip-magic"],
    ids=["empty", "text", "gzip-magic-then-garbage"],
)
async def test_input_that_is_not_a_tar_is_refused(tmp_path, blob):
    storage = await _target(None, tmp_path, _agent_id())
    try:
        await storage.add_conversation("user", "already here")
        with pytest.raises(BackupRestoreError, match="nothing was restored"):
            await storage.restore_from_backup_blob(blob)
        assert await _count(storage) == 1
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_a_tar_without_kestrel_db_is_refused(tmp_path):
    agent_id = _agent_id()
    blob = _backup(tmp_path, agent_id, ROWS, name="something-else.db")
    storage = await _target(None, tmp_path, agent_id)
    try:
        with pytest.raises(BackupRestoreError, match="no kestrel.db"):
            await storage.restore_from_backup_blob(blob)
        assert await _count(storage) == 0
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_a_kestrel_db_sqlite_cannot_read_is_refused(tmp_path):
    not_sqlite = tmp_path / "kestrel.db"
    not_sqlite.write_bytes(b"plain text, not a database" * 100)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(str(not_sqlite), arcname="kestrel.db")
    storage = await _target(None, tmp_path, _agent_id())
    try:
        with pytest.raises(BackupRestoreError, match="could not be read"):
            await storage.restore_from_backup_blob(buffer.getvalue())
        assert await _count(storage) == 0
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_an_uncompressed_tar_still_restores(tmp_path):
    agent_id = _agent_id()
    blob = _backup(tmp_path, agent_id, ROWS, gzip=False)
    storage = await _target(None, tmp_path, agent_id)
    try:
        stats = await storage.restore_from_backup_blob(blob)
        assert stats["messages_restored"] == len(ROWS)
        assert await _count(storage) == len(ROWS)
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_the_import_tool_reports_a_refused_blob_as_a_failure(tmp_path):
    """``!import-sovereignty`` used to answer "Restored 0 conversation
    messages" for a payload that is not a backup at all."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock, patch

    from kestrel_sovereign.features.sovereignty.feature import SovereigntyFeature
    from kestrel_sovereign.privacy import PrivacyMode

    content_hash = "a" * 64
    storage = await _target(None, tmp_path, _agent_id())
    try:
        # A receipt recording a plaintext export, so the payload is taken as is.
        receipt = SimpleNamespace(
            node_id=content_hash,
            properties={"encryption_key_hash": None, "encrypted": False},
        )
        agent = SimpleNamespace(
            storage=SimpleNamespace(
                get_nodes_by_type=AsyncMock(return_value=[receipt]),
                restore_from_backup_blob=storage.restore_from_backup_blob,
                privacy_mode=PrivacyMode.NORMAL,
            ),
            features={},
            agent_id="did:test:me",
            did="did:test:me",
        )
        feature = SovereigntyFeature(agent)
        with patch(
            "kestrel_sovereign.features.sovereignty.feature.FilecoinAdapter"
        ) as adapter_cls:
            adapter_cls.return_value.retrieve_content = MagicMock(
                return_value=b"this payload is not a backup"
            )
            result = await feature.import_sovereignty(content_hash)

        assert result.status.value == "error", result
        assert "nothing was restored" in result.error
        assert await _count(storage) == 0
    finally:
        await storage.close()


# --- atomic and repeatable, on both backends --------------------------------


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_an_error_part_way_leaves_no_restored_row(db_backend, tmp_path, monkeypatch):
    agent_id = _agent_id()
    blob = _backup(tmp_path, agent_id, ROWS)
    storage = await _target(db_backend, tmp_path, agent_id)
    try:
        await storage.add_conversation("user", "already here")
        # Hooked at the backend, which every write path reaches.
        backend = storage.db.backend
        real_execute = backend.execute
        inserts = 0

        async def fail_on_third_insert(sql, params=()):
            nonlocal inserts
            if sql.startswith("INSERT INTO conversation_history"):
                inserts += 1
                if inserts == 3:
                    raise RuntimeError("disk went away mid-restore")
            return await real_execute(sql, params)

        monkeypatch.setattr(backend, "execute", fail_on_third_insert)
        # The transaction may wrap it (SQLite raises TransactionError).
        with pytest.raises(Exception, match="mid-restore"):
            await storage.restore_from_backup_blob(blob)
        monkeypatch.setattr(backend, "execute", real_execute)

        assert inserts == 3
        assert await _count(storage) == 1, "a failed restore left rows behind"

        # And the failed attempt does not stand in the way of the next one.
        stats = await storage.restore_from_backup_blob(blob)
        assert stats["messages_restored"] == len(ROWS)
        assert await _count(storage) == 1 + len(ROWS)
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_restoring_the_same_backup_twice_gives_the_same_rows(db_backend, tmp_path):
    agent_id = _agent_id()
    blob = _backup(tmp_path, agent_id, ROWS)
    storage = await _target(db_backend, tmp_path, agent_id)
    try:
        first = await storage.restore_from_backup_blob(blob)
        after_first = await _count(storage)
        second = await storage.restore_from_backup_blob(blob)

        assert first["messages_restored"] == len(ROWS)
        assert second["messages_restored"] == 0
        assert second["messages_already_present"] == len(ROWS)
        assert await _count(storage) == after_first == len(ROWS)
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_rows_a_backup_holds_twice_are_restored_twice_and_only_once_more(
    db_backend, tmp_path
):
    """Skipping is by count: a repeated turn inside one backup is history too."""
    agent_id = _agent_id()
    rows = ROWS + [ROWS[0]]  # "first" twice, same second
    blob = _backup(tmp_path, agent_id, rows)
    storage = await _target(db_backend, tmp_path, agent_id)
    try:
        assert (await storage.restore_from_backup_blob(blob))["messages_restored"] == 5
        assert (await storage.restore_from_backup_blob(blob))["messages_restored"] == 0
        assert await _count(storage) == 5
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_backup_of_this_history_restores_only_what_is_missing(
    db_backend, tmp_path
):
    """A newer backup over an older restore adds only the newer rows."""
    agent_id = _agent_id()
    storage = await _target(db_backend, tmp_path, agent_id)
    try:
        await storage.restore_from_backup_blob(_backup(tmp_path, agent_id, ROWS[:2]))
        stats = await storage.restore_from_backup_blob(_backup(tmp_path, agent_id, ROWS))
        assert stats["messages_restored"] == 2
        assert stats["messages_already_present"] == 2
        assert await _count(storage) == len(ROWS)
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_a_real_backup_round_trip_is_repeatable(tmp_path):
    """The same check on a blob made by ``create_backup_blob``, whose content
    column is ciphertext under ``KESTREL_DATA_KEY``."""
    agent_id = _agent_id()
    source = AsyncStorage(str(tmp_path / "real-source.db"), agent_id=agent_id)
    await source.initialize()
    try:
        await source.add_conversation("user", "hello")
        await source.add_conversation("assistant", "hi there")
        blob = await source.create_backup_blob()
    finally:
        await source.close()

    target = await _target(None, tmp_path, agent_id)
    try:
        assert (await target.restore_from_backup_blob(blob))["messages_restored"] == 2
        assert (await target.restore_from_backup_blob(blob))["messages_restored"] == 0
        contents = [
            m.get("content") for m in await target.get_conversation_history(limit=10)
        ]
        assert sorted(contents) == ["hello", "hi there"]
    finally:
        await target.close()
