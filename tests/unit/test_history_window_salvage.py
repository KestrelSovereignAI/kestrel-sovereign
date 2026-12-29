"""Commit real context turns with durable salvage enabled across a storage cut."""

from __future__ import annotations

import json

from kestrel_sovereign.agent.context_manager import CONTEXT_HISTORY_LIMIT, load_context_history
from kestrel_sovereign.agent.salvage import SalvageState
from kestrel_sovereign.agent.token_counter import _discovered_context_limits
from tests.unit.test_pinned_summary_slot import (  # noqa: F401 (fixture)
    FACT, FOLLOW_UP, add_messages, chat, words,
)


async def _commit(session):
    history = await load_context_history(
        session.privacy_agent.get_conversation_history, session_id=session.session_id)
    result = await session.manager.build_context(
        query=FOLLOW_UP, constitution=session.constitution, include_memories=False, include_rag=False,
        conversation_history=history, session_id=session.session_id)
    assert not result.degraded_mode, result.warnings
    return result.messages


async def _shifted_window(session, *, text="Earlier message"):
    """The limit drops the first question but loads its answer. Later pairs fit intact."""
    rows = [f"{n} {text}" for n in range(CONTEXT_HISTORY_LIMIT - 4)]
    await add_messages(session, ["First question", FACT, *rows])
    await session.privacy_agent.add_conversation(
        "user", "Notice", session_id=session.session_id, metadata={"operator_signal": True})
    await add_messages(session, ["Latest question", "Latest answer"])
    rows = await session.stored_rows()
    assert len(rows) == CONTEXT_HISTORY_LIMIT + 1
    return [row[0] for row in rows]


async def _metadata(session):
    return {row[0]: json.loads(row[3] or "{}") for row in await session.stored_rows()}


async def _assert_recallable(session, row_id):
    row = await session.manager.memory_retriever.load_recallable(row_id)
    assert row is not None
    assert (row["id"], row["content"]) == (row_id, FACT)


async def test_load_only_omissions_stay_recallable_without_recycling_markers(chat, monkeypatch):  # noqa: F811
    monkeypatch.setenv("KESTREL_CONTEXT_C_DURABLE_SALVAGE", "true")
    ids = await _shifted_window(chat)
    # Persist a full window of later turns, so any erroneous first marker would
    # reach the opening and could itself be salvaged on the next pass.
    turns = CONTEXT_HISTORY_LIMIT // 2 + 2
    for turn in range(turns):
        messages = await _commit(chat)
        if turn == 0:
            assert [row.row_id for row in messages] == ids[2:]
        await add_messages(chat, [FOLLOW_UP, f"Later reply {turn}"])
    metadata = await _metadata(chat)
    markers = {i: meta["original_message_ids"] for i, meta in metadata.items()
               if meta.get("type") == "salvage"}
    assert not markers
    assert len(metadata) == len(ids) + 2 * turns
    await _assert_recallable(chat, ids[1])


async def test_a_budget_cut_salvages_only_the_rows_after_the_load_cut(chat, monkeypatch):  # noqa: F811
    monkeypatch.setenv("KESTREL_CONTEXT_C_DURABLE_SALVAGE", "true")
    monkeypatch.setitem(_discovered_context_limits, chat.manager.model, 8192)
    ids = await _shifted_window(chat, text=words(chat, 0.05))
    messages = await _commit(chat)
    kept = [row.row_id for row in messages]
    assert kept and kept == ids[-len(kept):] and kept[-2:] == ids[-2:]
    budget_drop = ids[2:-len(kept)]
    assert budget_drop, "fixture must force token pruning after the detached reply"

    metadata = await _metadata(chat)
    (marker,) = [row_id for row_id, meta in metadata.items() if meta.get("type") == "salvage"]
    assert metadata[marker]["salvage_state"] == SalvageState.POINTER_ONLY
    assert metadata[marker]["session_id"] == chat.session_id
    assert metadata[marker]["original_message_ids"] == budget_drop
    assert [i for i, meta in metadata.items() if meta.get("excluded_from_context")] == budget_drop
    assert all(metadata[i]["summarized_into"] == str(marker) for i in budget_drop)
    await _assert_recallable(chat, ids[1])

    # Move the genuine marker to the opening. The next request can drop it
    # from replay without excluding it from storage or folding it into itself.
    await add_messages(chat, [FOLLOW_UP, "Short answer"] * (CONTEXT_HISTORY_LIMIT // 2 - 1))
    await chat.privacy_agent.add_conversation(
        "user", "Later notice", session_id=chat.session_id, metadata={"operator_signal": True})
    before = await chat.stored_rows()
    assert before[-CONTEXT_HISTORY_LIMIT][0] == marker
    follow_up = await _commit(chat)
    assert follow_up[0].row_id == before[1 - CONTEXT_HISTORY_LIMIT][0]
    assert await chat.stored_rows() == before
    await _assert_recallable(chat, ids[1])
