"""A transport clip must not make the next request open on its orphaned reply."""

import pytest

from kestrel_sovereign.agent.context_manager import CONTEXT_HISTORY_LIMIT
from kestrel_sovereign.agent.context_stages import ClippedQuestion, PinnedSummary
from kestrel_sovereign.agent.pinned_summary import PINNED_SUMMARY_KEY, pinned_summary_metadata
from tests.unit.test_latest_exchange_question import assert_history
from tests.unit.test_pinned_summary_slot import (  # noqa: F401 (fixture)
    FACT, FOLLOW_UP, add_summary, assert_sendable, chat, large_exchange, served, words,
)
from tests.unit.test_replay_without_retrieved_context import REPLY


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("clipped", [False, True])
async def test_a_live_commit_keeps_the_pair_available_for_the_next_turn(
    chat, monkeypatch, pinned, clipped,  # noqa: F811
):
    monkeypatch.setenv("KESTREL_CONTEXT_C_DURABLE_SALVAGE", "true")
    pin = await add_summary(chat, FACT) if pinned else None
    question, answer = large_exchange(chat, 0.4 if clipped else 0.02, 0.02)
    await chat.privacy_agent.add_conversation(
        **question, metadata={PINNED_SUMMARY_KEY: pin} if pinned else {},
        session_id=chat.session_id)
    await chat.privacy_agent.add_conversation(**answer, session_id=chat.session_id)
    original = await chat.stored_rows()
    rows = await chat.privacy_agent.get_conversation_history(
        limit=CONTEXT_HISTORY_LIMIT, session_id=chat.session_id)
    whole = chat.manager.context_builder.format_conversation_history(rows)
    pair_ids = [row[0] for row in original[-2:]]
    assert [m.row_id for m in whole] == pair_ids

    # A dry plan does not write a marker or exclude anything. Exercise the
    # live path, then store the follow-up and reload from the same database.
    live = await chat.manager.build_context(
        query=FOLLOW_UP, constitution=words(chat, 0.6), include_rag=False,
        conversation_history=rows, session_id=chat.session_id)
    assert not live.degraded_mode
    slot = live.messages[0] if pinned else None
    if pinned:
        assert isinstance(slot, PinnedSummary) and slot.row_id == pin
    assert_history(live.messages, ("S" if pinned else "") + ("ca" if clipped else "qa"),
                   slot, whole)
    assert isinstance(live.messages[-2], ClippedQuestion) is clipped
    await chat.privacy_agent.add_conversation(
        "user", FOLLOW_UP, metadata=pinned_summary_metadata(live), session_id=chat.session_id)
    await chat.privacy_agent.add_conversation("assistant", REPLY, session_id=chat.session_id)

    # The ordinary budget now fits the original exchange intact. A pin can
    # mask a missing question at the adapter, so inspect the history too.
    next_turn = await chat.plan(FOLLOW_UP)
    prepared, _ = await served(monkeypatch, chat.built, {"role": "user", "content": FOLLOW_UP})
    assert_sendable(prepared.messages)
    assert next_turn.formatted_history[:2] == whole
    assert [m.row_id for m in next_turn.formatted_history[:2]] == pair_ids
    assert prepared.messages[1:-1] == next_turn.messages
    assert (await chat.stored_rows())[:-2] == original
