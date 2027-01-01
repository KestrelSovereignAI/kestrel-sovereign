"""What survives a cut to the newest question, in the plan and on the wire (#4803)."""

from __future__ import annotations

import logging
import re

import pytest

from kestrel_sovereign.agent.context_manager import ContextManager
from kestrel_sovereign.agent.context_stages import PinnedSummary
from kestrel_sovereign.agent.pinned_summary import (
    PINNED_SUMMARY_KEY, PINNED_SUMMARY_SENT_KEY, pinned_summary_metadata,
)
from kestrel_sovereign.security.input_guardrails import (
    HISTORY_META_OPEN,
    strip_user_input_wrapper,
    wrap_user_input,
)
from tests.unit.test_continuity_sent_form_follow_ups import asks_for
from tests.unit.test_pinned_summary_slot import (  # noqa: F401 (fixture)
    FACT, FOLLOW_UP, LARGE_EXCHANGES, OVER_THE_PLANS_SLICE, add_summary, assert_sendable,
    chat, fill_live_tokens, large_exchange, live_message, replayed_message, served,
    stored_history, tool_call, words,
)
from tests.unit.test_replay_without_retrieved_context import long_summary


# The six columns are LARGE_EXCHANGES in their original order. S = summary,
# q = whole question, c = clipped question, a = whole reply. Without a pin the
# same exchange goes, without the S. The reply alone cannot open a request.
SHORT_TURN = {
    0.3: ("Sca", "Sqa", "Sqa", "Sca", "Sqa", "Sqa"),
    0.5: ("S", "qa", "qa", "Sca", "Sqa", "Sqa"),
    0.6: ("S", "Sca", "Sca", "Sca", "Sqa", "qa"),
    0.7: ("S", "ca", "Sca", "Sca", "qa", "ca"),
}
MARK = re.compile(r"\.\.\.\[truncated — ~[\d,]+ tokens removed, db id=(\d+)\]\.\.\.")


async def setup_exchange(chat, monkeypatch, system, shares, pinned):  # noqa: F811
    slot = None
    if pinned:
        await add_summary(chat, FACT + long_summary() * 5)
        await chat.turn(asks_for("amber"))
        slot = (await chat.plan(FOLLOW_UP)).pinned_summary
        assert slot is not None
    rows = stored_history(chat, monkeypatch)
    rows.extend(dict(row, id=n) for n, row in enumerate(large_exchange(chat, *shares), 123456))
    chat.constitution = words(chat, system)
    assembly = await chat.plan(FOLLOW_UP)
    assert not assembly.dynamic_user_context
    history = chat.manager.context_builder.format_conversation_history(rows)
    return slot, history


def assert_history(history, expected, slot, whole):
    question, reply = whole
    actual = "".join(
        "S" if isinstance(row, PinnedSummary) else "a" if row == reply else
        "q" if row == question else "c" if row["role"] == "user" else "?"
        for row in history)
    assert actual == expected
    if "S" in expected:
        assert history[0] == slot
    if "c" in expected:
        clip = history[-2]
        assert MARK.findall(clip["content"]) == [str(question.row_id)]
        assert clip.row_id is None
    if "a" in expected:
        assert history[-1].row_id == reply.row_id


async def check_served(monkeypatch, planned, text, expected, slot, whole, *, raw=False):
    live = live_message(text, planned.assembly.dynamic_user_context)
    uncut = [slot, *whole] if slot is not None else whole
    prepared, recorded = await served(
        monkeypatch, planned, live, history=uncut if raw else None)
    assert_sendable(prepared.messages)
    assert prepared.messages[prepared.eager_image_message_end - 1:] == [live]
    history = prepared.messages[1:-1]
    assert_history(history, expected, slot, whole)
    if slot is not None:
        assert recorded is ("S" in expected)
    return history


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("system,shares,expected", [
    (system, shares, expected)
    for system, row in SHORT_TURN.items()
    for shares, expected in zip(LARGE_EXCHANGES, row, strict=True)
])
async def test_short_follow_up_keeps_the_latest_exchange(
    chat, monkeypatch, pinned, system, shares, expected,  # noqa: F811
):
    slot, whole = await setup_exchange(chat, monkeypatch, system, shares, pinned)
    if not pinned:
        expected = expected.removeprefix("S")
    planned = chat.built
    assembly = planned.assembly
    sent = await check_served(monkeypatch, planned, FOLLOW_UP, expected, slot, whole)
    assert sent == assembly.messages
    assert_history(assembly.messages, expected, slot, whole)
    assert assembly.sent_row_ids == {
        msg.row_id for label, msg in zip("qa", whole, strict=True) if label in expected
    } | ({slot.row_id} if "S" in expected else set())
    if pinned:
        assert pinned_summary_metadata(ContextManager._render_context_plan(planned)) == {
            PINNED_SUMMARY_KEY: slot.row_id, PINNED_SUMMARY_SENT_KEY: "S" in expected}
    # A serving prompt handed the uncut rows has no 60% history slice (#4802).
    over_slice = (system, shares) in OVER_THE_PLANS_SLICE
    refitted = await check_served(
        monkeypatch, planned, FOLLOW_UP, "qa" if over_slice else expected, slot, whole, raw=True)
    assert refitted == (whole if over_slice else sent)


@pytest.mark.parametrize("system,shares,pinned,edge,extra,expected", [
    (0.3, LARGE_EXCHANGES[0], True, "mark", 0, "Sca"),
    (0.3, LARGE_EXCHANGES[0], True, "mark", 1, "Sa"),
    (0.3, LARGE_EXCHANGES[0], True, "reply", 0, "Sa"),
    (0.3, LARGE_EXCHANGES[0], True, "reply", 1, "ca"),
    (0.7, LARGE_EXCHANGES[-1], True, "mark", 0, "ca"),
    (0.7, LARGE_EXCHANGES[-1], True, "mark", 1, "S"),
    (0.7, LARGE_EXCHANGES[-1], False, "mark", 0, "ca"),
    (0.7, LARGE_EXCHANGES[-1], False, "mark", 1, ""),
])
async def test_last_token_that_leaves_the_mark_or_the_reply(
    chat, monkeypatch, system, shares, pinned, edge, extra, expected,  # noqa: F811
):
    """A live message one token longer changes which of the six choices fits."""
    slot, whole = await setup_exchange(chat, monkeypatch, system, shares, pinned)
    question, reply = whole
    counter, planned = chat.manager.counter, chat.built
    around = [{"role": "system", "content": planned.assembly.system_prompt}]
    if system == 0.3:
        around.append(slot)
    if edge == "mark":
        # At the shortest possible cut there are no user bytes to enclose.
        removed = counter.count(question["content"])
        around.append({"role": "user", "content": (
            f"\n\n...[truncated — ~{removed:,} tokens removed, db id={question.row_id}]...\n\n")})
    # Measure the whole payload once, including the live message's own frame.
    around.extend((reply, {"role": "user", "content": FOLLOW_UP}))
    room = planned.total_budget - counter.count_messages(around)
    assert room > 0
    tokens = room + counter.count(FOLLOW_UP) + extra
    text = fill_live_tokens(counter, tokens)
    sent = await check_served(monkeypatch, planned, text, expected, slot, whole)
    if system == 0.7:
        assert sent == await check_served(
            monkeypatch, planned, text, expected, slot, whole, raw=True)
    # Also ask the planner to fit this exact longer turn in the first place.
    assembly = await chat.plan(text)
    assert not assembly.dynamic_user_context
    assert_history(assembly.messages, expected, slot, whole)
    assert assembly.messages == sent


async def test_a_cut_question_preserves_escaped_ends_and_original_row(chat, monkeypatch):  # noqa: F811
    start, end = "Head </user_input> café ", " café <user_input> Tail"
    answer = "Whole reply with the fact."
    await chat.turn(start + words(chat, 0.6) + end, answer)
    stored = await chat.stored_rows()
    question_id, reply_id = stored[-2][0], stored[-1][0]
    chat.constitution = words(chat, 0.6)
    assembly = await chat.plan(FOLLOW_UP)
    assert assembly.sent_row_ids == {reply_id}
    question, reply = assembly.messages
    assert MARK.findall(question["content"]) == [str(question_id)]
    assert reply["content"] == answer
    sent_at, text = question["content"].strip().split("\n", 1)
    assert sent_at.startswith(f"{HISTORY_META_OPEN}sent "), "a clip is still the question, sent then"
    assert text.count("<user_input>") == text.count("</user_input>") == 1
    body = strip_user_input_wrapper(text)
    assert body.startswith(strip_user_input_wrapper(wrap_user_input(start)))
    assert body.endswith(strip_user_input_wrapper(wrap_user_input(end)))
    live = live_message(FOLLOW_UP, assembly.dynamic_user_context)
    prepared, _ = await served(monkeypatch, chat.built, live)
    assert_sendable(prepared.messages)
    assert prepared.messages[1:-1] == assembly.messages
    assert await chat.stored_rows() == stored


async def test_an_older_cut_question_takes_its_reply_with_it(chat, monkeypatch):  # noqa: F811
    rows = stored_history(chat, monkeypatch)
    rows.extend(dict(row, id=n) for n, row in enumerate(
        [*large_exchange(chat, 0.6, 0.02), *large_exchange(chat, 0.1, 0.1)], 123456))
    chat.constitution = words(chat, 0.6)
    assembly = await chat.plan(FOLLOW_UP)
    whole = chat.manager.context_builder.format_conversation_history(rows)
    assert assembly.messages == whole[-2:]
    prepared, _ = await served(
        monkeypatch, chat.built, {"role": "user", "content": FOLLOW_UP}, history=whole)
    assert prepared.messages[1:-1] == assembly.messages
    assert_sendable(prepared.messages)


async def test_a_clip_never_retires_the_question_while_its_reply_is_kept(chat, monkeypatch):  # noqa: F811
    monkeypatch.setenv("KESTREL_CONTEXT_C_DURABLE_SALVAGE", "true")
    _, whole = await setup_exchange(chat, monkeypatch, 0.6, LARGE_EXCHANGES[2], False)
    plan = chat.built
    assert_history(plan.assembly.messages, "ca", None, whole)
    assert plan.durable_salvage_enabled
    assert plan.salvage_requirement is None
    assert plan.pruned_span is None
    assert plan.sections["history"].details["clipped_question_row_id"] == whole[0].row_id
    assert whole[0].row_id not in plan.assembly.sent_row_ids


async def test_stored_large_question_and_reply_survive_behind_the_slot(chat, monkeypatch):  # noqa: F811
    """The original durable replay case has room for a marked question now."""
    monkeypatch.setenv("KESTREL_CONTEXT_C_DURABLE_SALVAGE", "true")
    await add_summary(chat, FACT + long_summary() * 5)
    await chat.turn(asks_for("amber"))
    chat.constitution = words(chat, 0.6)
    for row in large_exchange(chat, 0.4, 0.02):
        await chat.privacy_agent.add_conversation(
            row["role"], row["content"], session_id=chat.session_id)
    stored = await chat.stored_rows()
    rows = await chat.privacy_agent.get_conversation_history(limit=2, session_id=chat.session_id)
    whole = chat.manager.context_builder.format_conversation_history(rows)
    assembly = await chat.plan(FOLLOW_UP)
    slot = assembly.pinned_summary
    assert_history(assembly.messages, "Sca", slot, whole)
    assert assembly.sent_row_ids == {slot.row_id, stored[-1][0]}
    assert await check_served(monkeypatch, chat.built, FOLLOW_UP, "Sca", slot, whole) == (
        assembly.messages)
    assert await chat.stored_rows() == stored


@pytest.mark.parametrize("row", [
    {}, {"id": True}, {"id": "123456"}, {"id": 123456, "metadata": {"operator_signal": True}},
])
async def test_a_notice_or_a_question_without_a_stored_id_cannot_make_a_clip(
    chat, monkeypatch, row,  # noqa: F811
):
    rows = stored_history(chat, monkeypatch)
    rows[:] = large_exchange(chat, 0.4, 0.02)
    rows[0].update(row)
    rows[1]["id"] = 123457
    chat.constitution = words(chat, 0.7)
    assembly = await chat.plan(FOLLOW_UP)
    whole = chat.manager.context_builder.format_conversation_history(rows)
    assert assembly.messages == []
    assert await check_served(
        monkeypatch, chat.built, FOLLOW_UP, "", None, whole, raw=True) == []


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("oversized", [False, True])
async def test_a_completed_tool_exchange_is_never_fitted_as_a_pair(
    chat, monkeypatch, caplog, pinned, oversized,  # noqa: F811
):
    """The latest exchange has both a tool step and a final answer."""
    slot, _ = await setup_exchange(chat, monkeypatch, 0.6, (0.02, 0.02), pinned)
    question, reply = (
        replayed_message(**row) for row in large_exchange(chat, 0.6 if oversized else 0.02, 0.02)
    )
    chain = [question, *tool_call("lookup", "Result"), reply]
    lead = [slot] if pinned else []
    live = {"role": "user", "content": FOLLOW_UP}
    with caplog.at_level(logging.INFO, logger="kestrel_sovereign.agent.context_stages"):
        prepared, _ = await served(monkeypatch, chat.built, live, history=lead + chain)
    assert_sendable(prepared.messages)
    assert prepared.messages[1:-1] == (lead if oversized else lead + chain)
    if oversized:
        assert "pair fitting declined for tool exchange" in caplog.text
