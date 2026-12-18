"""``should_create_episode`` sees the inactivity gap on both backends (#4521).

``conversation_history.created_at`` comes back naive on both backends: SQLite
stores canonical ``YYYY-MM-DD HH:MM:SS`` text and PostgreSQL a ``timestamp``
column. Subtracting either from an aware ``now`` raised ``TypeError``, which
was swallowed, so the gap trigger never fired and ``quick_nap`` never
consolidated a session that had gone quiet.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.conversation_created_at import created_at_bind
from kestrel_sovereign.storage.memory_consolidator import MemoryConsolidator
from tests.utils.postgres_schema import (
    disposable_postgres_schema,
    postgres_test_url,
    with_search_path,
)

AGENT = "did:test:episode-gap"


async def _leave_schema_unchanged(db):
    """Schema initializer for the connection that only manages schemas."""


@pytest.fixture(params=["sqlite", "postgres"])
async def db(request, tmp_path):
    if request.param == "sqlite":
        database = await AsyncDatabase.sqlite(str(tmp_path / "episode_gap.db"))
        try:
            yield database
        finally:
            await database.close()
        return

    url = postgres_test_url()
    if not url:
        pytest.skip("TEST_POSTGRES_URL is not set")
    admin = await AsyncDatabase.postgres(
        url, schema_initializer=_leave_schema_unchanged
    )
    try:
        async with disposable_postgres_schema(admin, "episode_gap") as schema:
            database = await AsyncDatabase.postgres(with_search_path(url, schema))
            try:
                yield database
            finally:
                await database.close()
    finally:
        await admin.close()


async def _say_something(db: AsyncDatabase, *, minutes_ago: int) -> None:
    stamp = datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)
    await db.execute(
        "INSERT INTO conversation_history (agent_id, role, content, created_at) "
        "VALUES (?, ?, ?, ?)",
        (AGENT, "user", "hello", created_at_bind(db.backend_type, stamp)),
    )


@pytest.mark.asyncio
async def test_last_message_31_minutes_old_starts_an_episode(db):
    await _say_something(db, minutes_ago=31)

    assert await MemoryConsolidator(db, AGENT).should_create_episode() is True


@pytest.mark.asyncio
async def test_recent_message_does_not_start_an_episode(db):
    await _say_something(db, minutes_ago=5)

    assert await MemoryConsolidator(db, AGENT).should_create_episode() is False


@pytest.mark.asyncio
async def test_no_messages_does_not_start_an_episode(db):
    assert await MemoryConsolidator(db, AGENT).should_create_episode() is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored",
    [
        # SQLite's canonical text, PostgreSQL's native naive value, and an
        # aware value, all 31 minutes before now.
        "canonical-text",
        "naive-datetime",
        "aware-datetime",
    ],
)
async def test_every_stored_spelling_is_read_as_a_utc_instant(stored):
    then = datetime.now(timezone.utc) - timedelta(minutes=31)
    value = {
        "canonical-text": then.strftime("%Y-%m-%d %H:%M:%S"),
        "naive-datetime": then.replace(tzinfo=None),
        "aware-datetime": then.astimezone(timezone(timedelta(hours=9))),
    }[stored]
    fake = SimpleNamespace(
        backend_type="postgres", fetchone=AsyncMock(return_value=(value,))
    )

    assert await MemoryConsolidator(fake, AGENT).should_create_episode() is True


@pytest.mark.asyncio
async def test_unreadable_timestamp_is_reported_not_swallowed():
    fake = SimpleNamespace(
        backend_type="sqlite", fetchone=AsyncMock(return_value=(object(),))
    )

    with pytest.raises(TypeError, match="timestamp column value"):
        await MemoryConsolidator(fake, AGENT).should_create_episode()
