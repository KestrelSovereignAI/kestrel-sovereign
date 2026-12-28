"""Whether each fact the model is sent stands beside the time it was stated.

A recalled row is rendered with its time. A row of the turn's own history is
sent without one, so while a session's history holds a fact, nothing in the
context says when it was stated.
"""

from __future__ import annotations

import re
import uuid
from typing import NamedTuple

import pytest

from tests.unit.test_continuity_sent_form_follow_ups import booted

#: One fact a month, oldest first: ``(beacon, channel, minute it was stated)``.
FACTS = tuple(
    (f"B{n:02d}", f"CH-{n}{n}{n}", f"2026-{n + 2:02d}-{n + 1:02d} 09:{14 + n}") for n in range(1, 9)
)
#: A context splits into recalled items and whatever surrounds them.
ITEM = re.compile(r"(?=\[Memory \d+\] )|</memories>")


class Mention(NamedTuple):
    source: str
    channel: str
    dated: bool


def question(beacon: str) -> str:
    return f"Which channel does synthetic beacon {beacon} transmit on?"


def mentions(assembly) -> list[Mention]:
    """Every fact in the context, once per history message or recalled item that names it."""
    texts = [("history", message["content"]) for message in assembly.messages]
    texts += [("recalled", item) for item in ITEM.split(assembly.dynamic_user_context)]
    return [Mention(source, channel, minute in text)
            for source, text in texts for _, channel, minute in FACTS if channel in text]


@pytest.fixture
async def chat(tmp_path):
    """A session that stated every fact, each turn dated to its own day."""
    async with booted(tmp_path / "kestrel.db", str(uuid.uuid4())) as opened:
        for beacon, channel, minute in FACTS:
            stored = len(await opened.stored_rows())
            await opened.turn(f"For the record, synthetic beacon {beacon} transmits on {channel}.")
            for row in (await opened.stored_rows())[stored:]:
                await opened.raw.db.execute_commit(
                    "UPDATE conversation_history SET created_at = ? WHERE id = ?",
                    (f"{minute}:00", row[0]))
        yield opened


async def asked(chat) -> list[Mention]:
    return [mention for beacon, _, _ in FACTS
            for mention in mentions(await chat.plan(question(beacon)))]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "history rows are sent without the time they were stated"))
async def test_every_fact_in_the_sent_context_is_beside_the_time_it_was_stated(chat):
    found = await asked(chat)
    undated = [mention for mention in found if not mention.dated]
    assert not undated, f"{len(undated)} of {len(found)} mentions carry no time of their own"


async def asked_in_a_new_session(chat) -> list[Mention]:
    """Each fact is asked for on its own turn, and each reply states it."""
    chat.session_id = str(uuid.uuid4())
    found = []
    for beacon, channel, _ in FACTS:
        assembly, _ = await chat.turn(question(beacon), reply=f"It transmits on {channel}.")
        found += mentions(assembly)
    return found


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "a reply that repeats a recalled fact carries at most the reply's own time"))
async def test_a_fact_kept_by_a_reply_is_beside_the_time_it_was_stated(chat):
    """Showing when each history row was sent does not close this one."""
    found = await asked_in_a_new_session(chat)
    undated = [mention for mention in found if not mention.dated]
    assert not undated, f"{len(undated)} of {len(found)} mentions carry no time of their own"


async def test_a_fact_kept_by_a_reply_stays_in_context_without_its_time(chat):
    """The gap above, exactly: recalled once with its time, then carried by the reply."""
    found = await asked_in_a_new_session(chat)
    turns = len(FACTS)
    assert [m.source for m in found if m.dated] == ["recalled"] * turns
    assert [m.source for m in found if not m.dated] == ["history"] * (turns * (turns - 1) // 2)


async def test_only_history_rows_show_a_fact_without_its_time(chat):
    """The gap above, exactly: each fact is sent once, by history, and undated.

    In a new session the same facts are recalled, and each carries its time.
    """
    channels = {channel for _, channel, _ in FACTS}
    here = await asked(chat)
    assert {mention.source for mention in here} == {"history"}
    assert {mention.channel for mention in here} == channels
    assert len(here) == len(FACTS) ** 2, "each fact once per question"

    chat.session_id = str(uuid.uuid4())
    recalled = await asked(chat)
    assert {mention.source for mention in recalled} == {"recalled"}
    assert {mention.channel for mention in recalled} == channels
    assert all(mention.dated for mention in recalled)
