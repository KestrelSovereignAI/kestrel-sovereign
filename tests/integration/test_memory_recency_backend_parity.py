"""#4522: a memory's recency scores the same on SQLite and PostgreSQL.

``created_at`` comes back from SQLite as ISO text and from asyncpg as a naive
UTC ``datetime``. The retriever's recency score used the datetime unchanged, so
on PostgreSQL ``now - created`` raised ``TypeError`` and every memory scored
the neutral 0.5: recency dropped out of ranking there.

The value is read back through ``get_conversation_history``, the read the
retriever ranks, so each backend hands the scorer what it really stores.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from kestrel_sovereign.storage import AsyncStorage
from kestrel_sovereign.storage.conversation_created_at import created_at_bind
from kestrel_sovereign.storage.memory_retriever import MemoryRetriever


@pytest.fixture(autouse=True)
def _no_embeddings(monkeypatch):
    # Ranking inputs only; no embedding provider is involved.
    monkeypatch.setenv("KESTREL_DISABLE_CONVERSATION_EMBEDDINGS", "true")


async def _storage(db_backend, tmp_path, agent_id):
    if db_backend.backend_type == "sqlite":
        storage = AsyncStorage(
            str(tmp_path / "kestrel.db"), backend="sqlite", agent_id=agent_id
        )
    else:
        storage = AsyncStorage(
            backend="postgres", dsn=db_backend._dsn, agent_id=agent_id
        )
    await storage.initialize()
    return storage


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_stored_memory_decays_by_its_age_on_both_backends(
    db_backend, tmp_path
):
    agent_id = "did:test:recency-parity:" + uuid4().hex
    storage = await _storage(db_backend, tmp_path, agent_id)
    try:
        await storage.add_conversation("assistant", "a month-old memory")
        thirty_days_ago = datetime.now(timezone.utc) - timedelta(days=30)
        await storage.db.execute(
            "UPDATE conversation_history SET created_at = ? WHERE agent_id = ?",
            (created_at_bind(storage.backend_type, thirty_days_ago), agent_id),
        )

        history = await storage.conversation.get_conversation_history(limit=10)
        assert len(history) == 1
        stored = history[0]["created_at"]

        retriever = MemoryRetriever(None, None)
        score = retriever._score_recency(stored, 0.5)

        # The same instant as text, which SQLite already scored correctly.
        reference = retriever._score_recency(thirty_days_ago.isoformat(), 0.5)
        assert score != 0.5, (
            f"{storage.backend_type}: created_at {stored!r} "
            f"({type(stored).__name__}) fell back to the neutral score"
        )
        # Second-granularity storage moves the age by under a second.
        assert score == pytest.approx(reference, rel=1e-4, abs=0)
    finally:
        await storage.close()
