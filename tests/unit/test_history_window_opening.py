"""A storage limit can cut a conversation even when the whole loaded view fits.

Use real sent-form rows, the planning and serving stages, then both providers'
message converters. The look-behind probe belongs to neither replay nor salvage.
"""

from __future__ import annotations

import uuid

import pytest

from kestrel_sovereign.agent.context_manager import CONTEXT_HISTORY_LIMIT
from kestrel_sovereign.agent.context_stages import (
    HISTORY_WITHOUT_USER_DROPPED_KEY,
    dropped_history_metadata,
)
from kestrel_sovereign.agent.operator_signals import SOURCE_GOVERNANCE_DELTA
from tests.unit.test_continuity_sent_form_follow_ups import asks_for
from tests.unit.test_pinned_summary_slot import (  # noqa: F401 (fixture)
    FACT, FOLLOW_UP, add_messages, add_summary, assert_sendable, chat, served,
)


async def _check_cut(chat, monkeypatch, *, kept, dropped, pinned=False):  # noqa: F811
    """Compare the actual prompt and durable salvage inputs to the stored row IDs."""
    monkeypatch.setenv("KESTREL_CONTEXT_C_DURABLE_SALVAGE", "true")
    stored = await chat.stored_rows()
    assembly = await chat.plan(FOLLOW_UP)
    assert (assembly.pinned_summary is not None) == pinned
    live = {"role": "user", "content": FOLLOW_UP}
    prepared, _ = await served(monkeypatch, chat.built, live)
    assert_sendable(prepared.messages)
    assert prepared.messages[1:] == [*assembly.messages, live]
    assert [message.row_id for message in assembly.formatted_history] == kept
    details = chat.built.sections["history"].details
    assert details["messages_total"] == len(kept) + len(dropped)
    assert details["messages_kept_after_pruning"] == len(kept)
    assert chat.built.durable_salvage_enabled
    span = chat.built.pruned_span
    assert chat.built.salvage_requirement is span
    if dropped:
        assert span is not None
        assert span.dropped_ids == dropped
        assert span.total_dropped_count == len(dropped)
        assert span.session_id == chat.session_id
    else:
        assert span is None
    assert await chat.stored_rows() == stored, "planning and serving must not rewrite history"


# Each group of four covers the next four session sizes, from 51 through 70.
@pytest.mark.parametrize("pairs", [25, 27, 29, 31, 33])
@pytest.mark.parametrize("notices", [1, 2, 3, 4])
async def test_the_cut_keeps_every_complete_turn_and_only_accounts_for_a_detached_reply(
    chat, monkeypatch, pairs, notices,  # noqa: F811
):
    """An odd number of notices shifts the window onto a reply. Even counts do not."""
    await add_messages(chat, [f"Turn row {n}" for n in range(2 * (pairs - 1))])
    for n in range(notices):
        await chat.privacy_agent.add_conversation(
            "user", f"Notice {n}", session_id=chat.session_id, metadata={"operator_signal": True})
    await add_messages(chat, ["The last question", "The last reply"])
    ids = [row[0] for row in await chat.stored_rows()]
    assert len(ids) == 2 * pairs + notices
    window = ids[-CONTEXT_HISTORY_LIMIT:]
    orphan = notices % 2
    await _check_cut(chat, monkeypatch, kept=window[orphan:], dropped=window[:orphan])


@pytest.mark.parametrize("size", [49, 50])
@pytest.mark.parametrize("role", ["assistant", "system"])
async def test_a_genuine_first_message_survives_an_uncut_load_even_with_other_session_noise(
    chat, size, role,  # noqa: F811
):
    """Exactly 50 rows in this session are not evidence of a missing question."""
    opener = "Synthetic greeting." if role == "assistant" else "Synthetic digest."
    if role == "assistant":
        await chat.privacy_agent.add_conversation(role, opener, session_id=chat.session_id)
    else:
        await add_summary(chat, opener, session_id=chat.session_id)
    await add_messages(chat, [f"Local row {n}" for n in range(size - 1)])
    ids = [row[0] for row in await chat.stored_rows()]
    assert len(ids) == size
    for n in range(2):
        await chat.privacy_agent.add_conversation(
            "assistant", f"Other chat {n}", session_id=str(uuid.uuid4()))
    assembly = await chat.plan(FOLLOW_UP)
    assert [message.row_id for message in assembly.formatted_history] == ids
    assert assembly.formatted_history[0] == {"role": role, "content": opener}
    assert chat.built.pruned_span is None


async def test_a_filtered_notice_does_not_erase_the_cut_or_get_salvaged(chat, monkeypatch):  # noqa: F811
    """Filtering the first loaded row leaves just 49, still beginning with an orphan."""
    await add_messages(chat, ["Question outside the window"])
    await chat.privacy_agent.add_conversation(
        "user", "Old governance", session_id=chat.session_id,
        metadata={"operator_signal": True, "operator_signal_sources": [SOURCE_GOVERNANCE_DELTA]})
    await chat.privacy_agent.add_conversation(
        "assistant", "Reply without its question", session_id=chat.session_id)
    await add_messages(chat, [f"Complete row {n}" for n in range(48)])
    ids = [row[0] for row in await chat.stored_rows()]
    await _check_cut(chat, monkeypatch, kept=ids[3:], dropped=[ids[2]])


async def test_a_pin_cannot_disguise_an_orphan_at_the_storage_cut(chat, monkeypatch):  # noqa: F811
    """A later serving attempt could lose the pin. The detached reply must already be gone."""
    await add_summary(chat, FACT)
    await add_messages(chat, [f"Local row {n}" for n in range(48)])
    await chat.privacy_agent.add_conversation(
        "user", "Notice", session_id=chat.session_id, metadata={"operator_signal": True})
    await chat.turn(asks_for("amber"))
    ids = [row[0] for row in await chat.stored_rows()][1:]  # Skip the other session's summary.
    assert len(ids) == 51
    await _check_cut(chat, monkeypatch, kept=ids[2:], dropped=[ids[1]], pinned=True)


async def test_a_window_of_replies_reports_the_entire_loaded_loss(chat, monkeypatch):  # noqa: F811
    await add_messages(chat, ["The only question"])
    for n in range(CONTEXT_HISTORY_LIMIT):
        await chat.privacy_agent.add_conversation(
            "assistant", f"Reply {n}", session_id=chat.session_id)
    ids = [row[0] for row in await chat.stored_rows()]
    await _check_cut(chat, monkeypatch, kept=[], dropped=ids[1:])
    assert dropped_history_metadata(chat.built.assembly) == {HISTORY_WITHOUT_USER_DROPPED_KEY: True}


@pytest.mark.parametrize("earlier_question", [False, True])
async def test_compacted_rows_can_hide_the_cut_but_cannot_prove_one(
    chat, monkeypatch, earlier_question,  # noqa: F811
):
    """The same 49 visible rows follow several excluded rows spanning the limit."""
    if earlier_question:
        await add_messages(chat, ["The older visible question"])
    for n in range(4):
        await chat.privacy_agent.add_conversation(
            "assistant", f"Compacted {n}", session_id=chat.session_id,
            metadata={"excluded_from_context": True})
    await chat.privacy_agent.add_conversation(
        "assistant", "First visible reply", session_id=chat.session_id)
    await add_messages(chat, [f"Later row {n}" for n in range(48)])
    visible = [row[0] for row in (await chat.stored_rows())[-49:]]
    if earlier_question:
        await _check_cut(chat, monkeypatch, kept=visible[1:], dropped=visible[:1])
    else:
        assembly = await chat.plan(FOLLOW_UP)
        assert [message.row_id for message in assembly.formatted_history] == visible
        assert chat.built.pruned_span is None
