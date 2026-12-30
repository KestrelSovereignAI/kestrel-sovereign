"""Whether a recalled fact says when it was stated and where it came from.

A model can tell a fresh fact from a stale one only by what stands beside it.
Two paths bring facts back, and both are checked here:

* the memories block of the next turn's context (lexical memory retrieval,
  rendered by ``MemoryManager.retrieve_memories``);
* ``search_memory`` results, as the tool returns them to the model.

Three phases on one database file:

1. ``before_reset``: the running agent, in the session that stated the facts;
2. ``after_reset``: a fresh boot on the same file, a new session;
3. ``after_compaction_and_reset``: the history compacted through
   ``!context compact`` with a canned faithful summary that names no dates,
   then a fresh boot and a new session.

Facts are stated at known, distinct times. ``add_conversation`` stamps rows with
the database clock and takes no time, so each turn's two rows are backdated in
the test's own database to the fact's day, oldest first: ids and times rise
together, as they do for an agent that stated them over months.

The agent is the synthetic one of ``test_continuity_after_reset``. A property
that does not hold today is a strict xfail that names the gap.
"""

from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence

import pytest

from kestrel_sdk.tools.result import ToolResultStatus
from tests.unit.test_continuity_after_reset import (
    CANNED_ASSISTANT_REPLY,
    CannedModel,
    Shell,
    boot,
    persist_turn,
    turn_context,
)


@dataclass(frozen=True)
class StatedFact:
    beacon: str
    channel: str
    stated_at: datetime

    @property
    def statement(self) -> str:
        return f"For the record, synthetic beacon {self.beacon} transmits on channel {self.channel}."

    @property
    def question(self) -> str:
        return f"Which channel does synthetic beacon {self.beacon} transmit on?"

    @property
    def key(self) -> str:
        return f"synthetic beacon {self.beacon}"

    @property
    def stamp(self) -> str:
        return self.stated_at.strftime("%Y-%m-%d %H:%M:%S")

    @property
    def minute(self) -> str:
        """The resolution the memories block renders a time at."""
        return self.stated_at.strftime("%Y-%m-%d %H:%M")


_CHANNELS = (
    "CH-AURORA-118", "CH-BRACKEN-227", "CH-CINDER-336", "CH-DELTA-445",
    "CH-ESKER-554", "CH-FALLOW-663", "CH-GLACIER-772", "CH-HEATH-881",
)
#: Oldest first, one a month, each at a distinct minute, all before this run.
FACTS = tuple(
    StatedFact(
        beacon=f"B{index + 1:02d}",
        channel=channel,
        stated_at=datetime(2026, 3 + index, 2 + index, 9, 15 + index),
    )
    for index, channel in enumerate(_CHANNELS)
)
BROAD_QUESTION = "Which channel does each synthetic beacon transmit on?"
BROAD_KEY = "synthetic beacon"
#: ``compact_context(keep_recent=...)``: the last two turns stay verbatim.
KEEP_RECENT = 4
COMPACTED = FACTS[:-KEEP_RECENT // 2]
FAITHFUL_SUMMARY = "The user recorded these beacon channels: " + "; ".join(
    f"synthetic beacon {f.beacon} transmits on channel {f.channel}" for f in COMPACTED
) + "."
SUMMARY_MARKER_PREFIX = "[COMPACTED CONTEXT"
MEMORIES = ("memories_block/per_fact", "memories_block/broad")
SEARCHES = ("search_memory/per_fact", "search_memory/broad")

#: A memories-block item: ``[Memory k] (time) Role: content`` then its scores.
MEMORY_ITEM = re.compile(
    r"\[Memory (?P<index>\d+)\] \((?P<time>[^)]*)\) (?P<body>.*?)\n"
    r"  Importance: [-\d.]+, Emotion: [-\d.]+",
    re.S,
)
VISIBLE_TIME = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}")
#: An id the model could cite: a labelled number. ``[Memory k]`` is the item's
#: place in the block, not a record id, and does not match.
VISIBLE_SOURCE_ID = re.compile(
    r"\b(?:message[_ ]?id|msg[_ ]?id|source[_ ]?id|row[_ ]?id|node[_ ]?id|id)\s*[:=#]\s*\d+",
    re.I,
)


@dataclass
class Sources:
    """What each retrievable row is: a planted fact's turn, or the summary."""

    fact_by_row: Dict[int, StatedFact]
    summary_row: Optional[int] = None
    summary_time: Optional[datetime] = None


async def state_fact(shell: Shell, session_id: str, fact: StatedFact) -> int:
    """One turn stating ``fact`` as ``KestrelAgent`` persists it, then dated to its day."""
    user_id = await persist_turn(shell, session_id, fact.statement, CANNED_ASSISTANT_REPLY)
    conversation = shell.raw.conversation
    await conversation.db.execute_commit(
        "UPDATE conversation_history SET created_at = ? WHERE agent_id = ? AND id >= ?",
        (fact.stamp, conversation.agent_id, user_id),
    )
    return user_id


def _parse_time(text: Any) -> Optional[datetime]:
    match = re.match(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})", str(text or ""))
    return datetime.fromisoformat(f"{match.group(1)} {match.group(2)}") if match else None


def inversions(times: Sequence[Optional[datetime]]) -> Dict[str, int]:
    """Pairs served older-before-newer, against newest-first. Unknown times are skipped."""
    known = [t for t in times if t is not None]
    pairs = len(known) * (len(known) - 1) // 2
    count = sum(1 for i, a in enumerate(known) for b in known[i + 1:] if a < b)
    return {"inversions": count, "pairs": pairs}


def describe_item(*, source: str, true_time: Optional[datetime], shown_time: Optional[str],
                  source_id_visible: bool, facts_named: List[StatedFact]) -> Dict[str, Any]:
    time_visible = bool(shown_time and VISIBLE_TIME.search(shown_time))
    return {
        "source": source,
        "true_time": true_time.isoformat(sep=" ") if true_time else None,
        "shown_time": shown_time,
        "time_visible": time_visible,
        "source_id_visible": source_id_visible,
        "facts_named": [f.beacon for f in facts_named],
        # Each fact this item names, and whether the time beside it is the
        # time that fact was stated.
        "facts_with_own_time": [
            f.beacon for f in facts_named
            if time_visible and str(shown_time).replace("T", " ").startswith(f.minute)
        ],
    }


def memory_items(block: str, sources: Sources) -> List[Dict[str, Any]]:
    """Every item of a rendered memories block, in the order the model reads them."""
    items = []
    for match in MEMORY_ITEM.finditer(block or ""):
        body = match.group("body")
        named = [f for f in FACTS if f.channel in body]
        if SUMMARY_MARKER_PREFIX in body:
            source, true_time = "summary", sources.summary_time
        elif len(named) == 1:
            source, true_time = named[0].beacon, named[0].stated_at
        else:
            source, true_time = "other", None
        items.append(describe_item(
            source=source, true_time=true_time, shown_time=match.group("time"),
            source_id_visible=bool(VISIBLE_SOURCE_ID.search(match.group(0))),
            facts_named=named,
        ))
    return items


def search_items(results: List[Dict[str, Any]], sources: Sources) -> List[Dict[str, Any]]:
    """Every ``search_memory`` hit, in the order the tool returns them."""
    items = []
    for hit in results:
        row = hit.get("message_id")
        fact = sources.fact_by_row.get(row)
        if fact is not None:
            source, true_time = fact.beacon, fact.stated_at
        elif row is not None and row == sources.summary_row:
            source, true_time = "summary", sources.summary_time
        else:
            source, true_time = "other", None
        snippet = str(hit.get("snippet", ""))
        items.append(describe_item(
            source=source, true_time=true_time, shown_time=hit.get("timestamp"),
            source_id_visible=isinstance(row, int),
            facts_named=[f for f in FACTS if f.channel in snippet],
        ))
    return items


def tally(item_lists: List[List[Dict[str, Any]]]) -> Dict[str, int]:
    """Shares over every item served, and order over each result list."""
    items = [item for items in item_lists for item in items]
    named = [(item, beacon) for item in items for beacon in item["facts_named"]]
    orders = [inversions([_parse_time(i["true_time"]) for i in items]) for items in item_lists]
    return {
        "items": len(items),
        "with_visible_time": sum(i["time_visible"] for i in items),
        "with_visible_source_id": sum(i["source_id_visible"] for i in items),
        "fact_mentions": len(named),
        "fact_mentions_with_own_time": sum(b in i["facts_with_own_time"] for i, b in named),
        "inversions": sum(o["inversions"] for o in orders),
        "pairs": sum(o["pairs"] for o in orders),
    }


async def measure(shell: Shell, session_id: str, sources: Sources) -> Dict[str, Dict[str, int]]:
    """Both paths, for one question per fact and one broad question."""
    per_fact_memories, per_fact_search = [], []
    for fact in FACTS:
        context = await turn_context(shell, session_id, fact.question)
        per_fact_memories.append(memory_items(context["memories"], sources))
        search = await shell.memory.search_memory(query=fact.key)
        assert search.status is ToolResultStatus.OK, search
        per_fact_search.append(search_items(search.data["results"], sources))
    broad_context = await turn_context(shell, session_id, BROAD_QUESTION)
    broad_memories = memory_items(broad_context["memories"], sources)
    broad = await shell.memory.search_memory(query=BROAD_KEY)
    assert broad.status is ToolResultStatus.OK, broad
    broad_search = search_items(broad.data["results"], sources)
    return {
        "memories_block/per_fact": tally(per_fact_memories),
        "memories_block/broad": tally([broad_memories]),
        "search_memory/per_fact": tally(per_fact_search),
        "search_memory/broad": tally([broad_search]),
    }


@asynccontextmanager
async def booted(path: Path, model: CannedModel) -> AsyncIterator[Shell]:
    """One boot, closed however the block ends (an open shell keeps the run alive)."""
    shell = await boot(path, model)
    try:
        yield shell
    finally:
        await shell.close()


async def compaction_markers(shell: Shell) -> List[Dict[str, Any]]:
    """Every compaction marker row of the agent, read by its stored type.

    The marker of ``!context compact`` carries no session, and with the facts
    dated months back it is not in the stating session's history window, so it
    is read here from the test's own database (metadata is stored as JSON).
    """
    conversation = shell.raw.conversation
    rows = await conversation.db.fetchall(
        "SELECT id, created_at, session_id FROM conversation_history "
        "WHERE agent_id = ? AND metadata LIKE ?",
        (conversation.agent_id, '%"type": "compaction"%'),
    )
    return [{"id": r[0], "created_at": r[1], "session_id": r[2]} for r in rows]


async def measured(tmp_path: Path) -> Dict[str, Dict[str, Dict[str, int]]]:
    """Each phase's tallies: before a reset, after one, and after compaction and another."""
    path = tmp_path / "agent" / "kestrel.db"
    path.parent.mkdir()
    model = CannedModel(FAITHFUL_SUMMARY)
    session_id = str(uuid.uuid4())
    sources = Sources(fact_by_row={})
    async with booted(path, model) as shell:
        for fact in FACTS:
            sources.fact_by_row[await state_fact(shell, session_id, fact)] = fact
        phases = {"before_reset": await measure(shell, session_id, sources)}

    async with booted(path, model) as shell:
        phases["after_reset"] = await measure(shell, str(uuid.uuid4()), sources)
        compaction = await shell.context.compact_context(keep_recent=KEEP_RECENT, force=True)
        assert compaction.status is ToolResultStatus.OK, compaction

    async with booted(path, model) as shell:
        markers = await compaction_markers(shell)
        assert len(markers) == 1, f"expected one compaction marker, found {markers}"
        sources.summary_row = markers[0]["id"]
        sources.summary_time = _parse_time(markers[0]["created_at"])
        phases["after_compaction_and_reset"] = await measure(shell, str(uuid.uuid4()), sources)

    return phases


async def test_what_is_recalled_says_when_it_was_stated(tmp_path):
    """What both paths deliver today.

    * The session that stated the facts holds them in its history, so its
      memories block repeats none of them. A new session's block serves them.
    * Every item carries a visible time, and every ``search_memory`` hit its
      message id.
    * Before compaction, every fact is beside the time it was stated.
    * A broad question is served newest first.
    """
    phases = await measured(tmp_path)
    for name in MEMORIES:
        assert phases["before_reset"].pop(name)["items"] == 0, (
            f"{name}: a row the history holds was recalled as well")
    for phase, paths in phases.items():
        for name, tallies in paths.items():
            where = f"{phase} {name}: {tallies}"
            assert tallies["items"] > 0, f"nothing was served: {where}"
            assert tallies["with_visible_time"] == tallies["items"], f"an item without a time: {where}"
            if name in SEARCHES:
                assert tallies["with_visible_source_id"] == tallies["items"], (
                    f"a search hit without its message id: {where}")
            if name.endswith("/broad"):
                assert tallies["pairs"] > 0 and tallies["inversions"] == 0, (
                    f"not served newest first: {where}")
            if phase != "after_compaction_and_reset":
                assert tallies["fact_mentions_with_own_time"] == tallies["fact_mentions"], (
                    f"a fact beside a time other than its own: {where}")


@pytest.mark.xfail(strict=True, reason=(
    "Measured gap: a memories-block item is rendered as '[Memory k] (time) Role: "
    "text' (memory_manager.retrieve_memories); k is its place in the block, and no "
    "message or record id is rendered, so 0 of the items served carry a source id "
    "the model could cite or read by, in every phase. search_memory hits do carry "
    "message_id."))
async def test_a_recalled_memory_names_its_source(tmp_path):
    for phase, paths in (await measured(tmp_path)).items():
        for name in MEMORIES:
            tallies = paths[name]
            assert tallies["with_visible_source_id"] == tallies["items"], (
                f"{phase} {name}: {tallies['with_visible_source_id']} of "
                f"{tallies['items']} memory items carry a source id")


@pytest.mark.xfail(strict=True, reason=(
    "Measured gap: compaction excludes the rows that stated the compacted facts, so "
    "after it those facts reach the memories block and search_memory only inside "
    "the summary row, beside the compaction time; the canned summary, like a "
    "summarizer that keeps no dates, names no stated times. Only the facts in the "
    "kept window stay beside their own time (search_memory still finds the "
    "excluded rows themselves, each with its own time)."))
async def test_a_fact_keeps_its_stated_time_after_compaction(tmp_path):
    for name, tallies in (await measured(tmp_path))["after_compaction_and_reset"].items():
        assert tallies["fact_mentions_with_own_time"] == tallies["fact_mentions"], (
            f"after compaction, {name}: {tallies['fact_mentions_with_own_time']} of "
            f"{tallies['fact_mentions']} fact mentions are beside the time the fact was stated")


@pytest.mark.xfail(strict=True, reason=(
    "Measured gap: search_history ranks a whole-query (exact) match first whatever "
    "its age, then the tokenized-fallback matches newest first, so a per-fact query "
    "('synthetic beacon B01') returns the oldest fact's row ahead of seven newer "
    "rows: 28 of 224 ordered pairs inverted before and after a reset."))
async def test_search_results_for_one_fact_are_newest_first(tmp_path):
    for phase, paths in (await measured(tmp_path)).items():
        tallies = paths["search_memory/per_fact"]
        assert tallies["inversions"] == 0, (
            f"{phase}: {tallies['inversions']} of {tallies['pairs']} ordered pairs of "
            "search_memory hits are older-before-newer")
