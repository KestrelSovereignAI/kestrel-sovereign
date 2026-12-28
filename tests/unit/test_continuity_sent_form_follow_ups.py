"""What a compaction summary's facts reach after a reset, with turns stored as they are sent.

A stored user turn carries the context it was sent with, and history replays it
without that context. Continuity checks that store plain user rows cannot see
the effect of that, so these store the sent form.

A compacted session keeps its summary as a row of its own history. A new
session reaches the summary only through memory retrieval, so a follow-up that
retrieves nothing does not see it. The xfail below names that gap.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

import pytest

from kestrel_sovereign.agent.context_manager import ContextManager
from kestrel_sovereign.storage.memory_system import MemorySystem
from tests.unit.test_replay_without_retrieved_context import AGENT_DID, Chat
from tests.utils.recall_storage import open_governed_storage

CODES = {"amber": "AMB-4417", "cobalt": "COB-9023", "jade": "JAD-5581"}
#: Short enough that the memories block shows the whole row.
SUMMARY = "; ".join(f"synthetic vault {vault} uses code {code}" for vault, code in CODES.items())
FOLLOW_UPS = {
    "trivial": "ok thanks",
    "vague": "Please carry on with that and finish the rest.",
    "unrelated": "Which colour should the garden fence be painted?",
}
NEW_SESSION_TURNS = 6


class CannedSummarizer:
    async def generate(self, **_kwargs) -> str:
        return SUMMARY


class RecallingChat(Chat):
    """:class:`Chat` with the agent's real memory retrieval."""

    def __init__(self, storage, raw, memory: MemorySystem):
        super().__init__(storage, raw, "")
        self.manager = ContextManager(
            storage=storage, agent_id=AGENT_DID,
            consolidator=memory.consolidator, memory_retriever=memory.retriever,
        )

    async def codes_seen(self, query: str) -> set[str]:
        assembly = await self.plan(query)
        text = "\n".join([assembly.dynamic_user_context,
                          *(m["content"] for m in assembly.formatted_history)])
        return {code for code in CODES.values() if code in text}


@asynccontextmanager
async def booted(path, session_id: str):
    storage, raw = await open_governed_storage(str(path), AGENT_DID)
    memory = MemorySystem(storage=raw, agent_id=AGENT_DID, privacy_storage=storage)
    await memory.initialize()
    try:
        chat = RecallingChat(storage, raw, memory)
        chat.session_id = session_id
        yield chat
    finally:
        await memory.shutdown()
        await raw.close()


def asks_for(vault: str) -> str:
    return f"What code does synthetic vault {vault} use?"


@pytest.fixture
async def compacted(tmp_path):
    """A session that stated every code, then was compacted. Tests reopen its file."""
    path, session_id = tmp_path / "kestrel.db", str(uuid.uuid4())
    async with booted(path, session_id) as chat:
        for vault, code in CODES.items():
            await chat.turn(f"Synthetic vault {vault} uses code {code}.")
        for filler in range(3):
            await chat.turn(f"Synthetic filler turn {filler}: nothing to record.")
        result = await chat.manager.compact_session(
            CannedSummarizer(), preserve_recent=4, force=True, session_id=session_id)
        assert result["success"], result
    return path, session_id


async def test_a_new_session_sees_every_summary_fact_when_it_asks(compacted):
    path, _ = compacted
    async with booted(path, str(uuid.uuid4())) as chat:
        for vault in CODES:
            assert await chat.codes_seen(asks_for(vault)) == set(CODES.values())
            await chat.turn(asks_for(vault))


@pytest.mark.parametrize("follow_up", list(FOLLOW_UPS))
async def test_the_compacted_session_sees_every_summary_fact_on_a_follow_up(compacted, follow_up):
    path, session_id = compacted
    async with booted(path, session_id) as chat:
        assert await chat.codes_seen(FOLLOW_UPS[follow_up]) == set(CODES.values())


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason="a new session's follow-up that retrieves nothing does not see the summary; "
           "needs one pinned summary slot in the turn context",
)
@pytest.mark.parametrize("follow_up", list(FOLLOW_UPS))
async def test_a_new_session_sees_every_summary_fact_on_every_follow_up(compacted, follow_up):
    path, _ = compacted
    vaults = list(CODES)
    seen = []
    async with booted(path, str(uuid.uuid4())) as chat:
        for turn in range(NEW_SESSION_TURNS):
            await chat.turn(asks_for(vaults[turn % len(vaults)]))
            seen.append(len(await chat.codes_seen(FOLLOW_UPS[follow_up])))
    assert seen == [len(CODES)] * NEW_SESSION_TURNS, f"facts seen per follow-up: {seen}"
