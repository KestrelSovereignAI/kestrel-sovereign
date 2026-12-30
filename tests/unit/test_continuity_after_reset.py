"""What an agent still knows after a reset, and how soon it notices a change.

Two properties of mechanisms that already exist, on the real storage, memory,
compaction and context planner:

* a reset keeps what compaction kept (retention);
* a decision that was replaced is served as its replacement from the next turn
  on (freshness).

Each test asserts only what a mechanism promises. A property the mechanisms do
not deliver is an ``xfail(strict=True)`` that names the gap, never a weakened
check.

The agent is synthetic (:data:`AGENT_DID`, on the test domain). It is put
together from the parts ``KestrelAgent`` boots:

* a SQLite ``AsyncStorage`` bound to the DID, behind ``PrivacyEnforcingStorage``
  in NORMAL mode (the only mode used here);
* the ``PrivacyAgent`` that writes and reads a turn's conversation rows;
* the ``MemorySystem``: concept linking, the regex claim router that turns
  "we decided ..." into ``decision`` nodes, and lexical memory retrieval;
* the ``ContextManager``: compaction, and the canonical context planner that
  production turns and the context-status endpoint both call;
* the Memory, Save and Context features (``mark_superseded``, ``recall``,
  ``search_memory``, ``compact_context``).

Only the model is a stand-in: the compaction summary and the reply to each turn
are canned, and no provider is configured.

A *reset* closes every object of the running agent and boots new ones on the
same database file. Turns are stored one layer below
``KestrelAgent.process_input``, the way it stores them.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from kestrel_sdk.tools.result import ToolResultStatus
from kestrel_sovereign.agent.context_manager import CONTEXT_HISTORY_LIMIT, ContextManager
from kestrel_sovereign.agent.context_stages import ContextBuildMode
from kestrel_sovereign.features.context.feature import ContextFeature
from kestrel_sovereign.features.memory.feature import MemoryFeature
from kestrel_sovereign.features.privacy.feature import PrivacyAgent
from kestrel_sovereign.features.save.feature import SaveFeature
from kestrel_sovereign.privacy import PrivacyMode
from kestrel_sovereign.storage.memory_system import MemorySystem
from kestrel_sovereign.storage.turn_provenance import turn_opener_metadata
from tests.utils.recall_storage import open_governed_storage

AGENT_DID = "did:web:agents.kestrel-sovereign.test:continuity-synthetic"
SYNTHETIC_CONSTITUTION = "Synthetic constitution of the continuity test agent."

#: Messages ``compact_context`` keeps verbatim (its ``keep_recent``).
PRESERVE_RECENT = 8
EXCHANGES = 20
CANNED_ASSISTANT_REPLY = "Noted. (canned assistant reply)"


@dataclass(frozen=True)
class Fact:
    vault: str
    value: str
    exchange: int

    @property
    def statement(self) -> str:
        return f"We decided that synthetic vault {self.vault} uses code {self.value}."

    @property
    def question(self) -> str:
        return f"Which code does synthetic vault {self.vault} use?"

    @property
    def key(self) -> str:
        return f"synthetic vault {self.vault}"


_CODES = (
    "AMBER-7731", "COBALT-2286", "DAHLIA-5410", "EMBER-3907", "FJORD-6152",
    "GARNET-8843", "HALCYON-1179", "INDIGO-4625", "JUNIPER-9068", "KESTRA-3394",
    "LUMEN-7240", "MARLIN-5581",
)
#: Exchanges that state a fact. With 20 exchanges and 8 messages kept, the
#: last four exchanges (16-19) survive compaction verbatim.
_FACT_EXCHANGES = (0, 1, 2, 4, 5, 7, 8, 10, 11, 17, 18, 19)
FACTS = tuple(
    Fact(vault=f"V{index + 1:02d}", value=code, exchange=exchange)
    for index, (code, exchange) in enumerate(zip(_CODES, _FACT_EXCHANGES))
)
K = len(FACTS)
FIRST_PRESERVED_EXCHANGE = EXCHANGES - PRESERVE_RECENT // 2
COMPACTED_FACTS = tuple(f for f in FACTS if f.exchange < FIRST_PRESERVED_EXCHANGE)
PRESERVED_FACTS = tuple(f for f in FACTS if f.exchange >= FIRST_PRESERVED_EXCHANGE)

#: The two canned summaries bracket a real summarizer. "faithful" names every
#: compacted fact, as a perfect summarizer would; "lossy" names none, as a weak
#: one might. Whatever comes back beyond the summary comes from the mechanism.
CANNED_SUMMARIES = {
    "faithful": "The user recorded these decisions: " + "; ".join(
        f"synthetic vault {f.vault} uses code {f.value}" for f in COMPACTED_FACTS
    ) + ".",
    "lossy": "The user and the assistant discussed codes for several synthetic vaults.",
}


class CannedModel:
    """The model behind ``agent.llm_service``: one canned reply, no provider.

    Records each prompt it is given. Only ``generate`` exists, with the exact
    keywords compaction passes, so any other model call fails loudly.
    """

    def __init__(self, reply: str):
        self.reply = reply
        self.prompts: List[str] = []

    async def generate(self, *, system_prompt: str, user_prompt: str,
                       model_override: Optional[str], session_id: Optional[str]) -> str:
        self.prompts.append(user_prompt)
        return self.reply


class SyntheticAgent:
    """The attributes features read from a booted agent, and nothing else."""

    def __init__(self, data_dir: Path):
        self.did = AGENT_DID
        self.agent_id = AGENT_DID
        self.agent_data_dir = str(data_dir)
        self.features: Dict[str, Any] = {}
        self.context_stats = None

    def get_feature(self, name: str) -> Any:
        return self.features.get(name)


@dataclass
class Shell:
    """One boot of the synthetic agent over one database file."""

    path: Path
    raw: Any
    agent: SyntheticAgent
    memory: MemoryFeature
    save: SaveFeature
    context: ContextFeature
    closed: bool = False

    async def close(self) -> None:
        await self.agent.memory_system.shutdown()
        await self.raw.close()
        self.closed = True


async def boot(path: Path, model: CannedModel) -> Shell:
    """Boot the agent's storage, memory and context parts as ``KestrelAgent`` does."""
    storage, raw = await open_governed_storage(str(path), AGENT_DID)
    agent = SyntheticAgent(path.parent)
    agent._raw_storage = raw
    agent.storage = storage
    agent.privacy_agent = PrivacyAgent(raw, PrivacyMode.NORMAL)
    agent.memory_system = MemorySystem(storage=raw, agent_id=AGENT_DID, privacy_storage=storage)
    await agent.memory_system.initialize()
    agent.context_manager = ContextManager(
        storage=storage,
        agent_id=AGENT_DID,
        consolidator=agent.memory_system.consolidator,
        memory_retriever=agent.memory_system.retriever,
    )
    agent.llm_service = model
    memory, save, context = MemoryFeature(agent), SaveFeature(agent), ContextFeature(agent)
    for feature in (memory, save, context):
        await feature.initialize()
        agent.features[type(feature).__name__] = feature
    return Shell(path=path, raw=raw, agent=agent, memory=memory, save=save, context=context)


async def persist_turn(shell: Shell, session_id: str, user_text: str, reply: str) -> int:
    """Persist one turn the way ``KestrelAgent`` does after a model reply.

    The user row and the reply through ``PrivacyAgent``; then the canonical
    post-storage memory path, ``link_and_route_message``, which links concepts
    and routes claims (a "we decided" sentence becomes a ``decision`` node).
    Emotional tagging (the agent's phase 1) is not run.
    """
    privacy_agent = shell.agent.privacy_agent
    user_id = await privacy_agent.add_conversation(
        "user", user_text, metadata=turn_opener_metadata(None), session_id=session_id,
    )
    await privacy_agent.add_conversation("assistant", reply, session_id=session_id)
    derived = await shell.agent.memory_system.link_and_route_message(
        message_id=user_id, content=user_text, role="user", metadata={},
    )
    if derived:
        await shell.raw.conversation.update_message_metadata(user_id, derived)
    return user_id


async def turn_history(shell: Shell, session_id: str) -> List[Dict[str, Any]]:
    """The history a turn of ``session_id`` reads (``KestrelAgent.process_input``)."""
    return await shell.agent.privacy_agent.get_conversation_history(
        limit=CONTEXT_HISTORY_LIMIT, session_id=session_id,
    )


async def turn_context(shell: Shell, session_id: str, query: str) -> Dict[str, Any]:
    """What the model would be sent for a turn asking ``query``.

    The canonical planner, read-only (DRY_RUN), fed the turn's history as the
    agent feeds it. ``history`` is the rendered history, one string per
    message; ``memories`` is the per-turn retrieved context block.
    """
    plan = await shell.agent.context_manager.build_context_plan(
        query=query,
        constitution=SYNTHETIC_CONSTITUTION,
        include_briefing=True,
        include_memories=True,
        include_rag=True,
        privacy_mode="NORMAL",
        conversation_history=await turn_history(shell, session_id),
        session_id=session_id,
        mode=ContextBuildMode.DRY_RUN,
    )
    return {
        "system": plan.assembly.system_prompt,
        "history": [str(m.get("content", "")) for m in plan.assembly.formatted_history],
        "memories": plan.assembly.dynamic_user_context,
    }


async def recall_decisions(shell: Shell, *, include_retired: bool = False) -> List[Dict[str, Any]]:
    """``recall(node_type="decision")``, the canonical claim read, as the model gets it."""
    result = await shell.save.recall(node_type="decision", limit=200, include_retired=include_retired)
    assert result.status is ToolResultStatus.OK, result
    return result.data["results"]


def _is_compaction_marker(message: Dict[str, Any]) -> bool:
    return (message.get("metadata") or {}).get("type") == "compaction"


# ---------------------------------------------------------------------------
# Retention: what a reset brings back
# ---------------------------------------------------------------------------


@dataclass
class Planted:
    session_id: str
    last_turns: List[tuple]
    summarizer_prompts: List[str]


async def plant_and_compact(shell: Shell, model: CannedModel) -> Planted:
    """Plant the K facts over 20 turns, then compact through ``!context compact``."""
    session_id = str(uuid.uuid4())
    facts_by_exchange = {f.exchange: f for f in FACTS}
    for exchange in range(EXCHANGES):
        fact = facts_by_exchange.get(exchange)
        text = fact.statement if fact else f"Synthetic filler turn {exchange}: nothing to record."
        await persist_turn(shell, session_id, text, CANNED_ASSISTANT_REPLY)
    before = await turn_history(shell, session_id)
    last_turns = [(m["role"], m["content"]) for m in before[-PRESERVE_RECENT:]]
    result = await shell.context.compact_context(keep_recent=PRESERVE_RECENT, force=True)
    assert result.status is ToolResultStatus.OK, result
    return Planted(
        session_id=session_id,
        last_turns=last_turns,
        summarizer_prompts=list(model.prompts),
    )


async def measure_after_reset(shell: Shell, planted: Planted) -> Dict[str, Any]:
    """What each surface brings back of the planted facts, from one freshly booted agent."""
    history = await turn_history(shell, planted.session_id)
    markers = [m for m in history if _is_compaction_marker(m)]
    compacted_ids = {
        int(i) for m in markers for i in (m.get("metadata") or {}).get("original_message_ids", [])
    }
    turns = [m for m in history if not _is_compaction_marker(m)]
    tail = [(m["role"], m["content"]) for m in turns[-PRESERVE_RECENT:]]
    new_session = str(uuid.uuid4())

    per_fact: Dict[str, Dict[str, bool]] = {}
    new_session_memories_sample = None
    for fact in FACTS:
        same = await turn_context(shell, planted.session_id, fact.question)
        fresh = await turn_context(shell, new_session, fact.question)
        if fact == COMPACTED_FACTS[-1]:
            new_session_memories_sample = fresh["memories"]
        search = await shell.memory.search_memory(query=fact.key)
        assert search.status is ToolResultStatus.OK, search
        per_fact[fact.vault] = {
            "same_session_history": any(fact.value in m for m in same["history"]),
            "same_session_memories": fact.value in same["memories"],
            "new_session_history": any(fact.value in m for m in fresh["history"]),
            "new_session_memories": fact.value in fresh["memories"],
            "search_memory": fact.value in json.dumps(search.data),
        }

    def count(*surfaces: str) -> int:
        return sum(any(seen[s] for s in surfaces) for seen in per_fact.values())

    return {
        "recovered": {
            "same_session_turn_context": count("same_session_history", "same_session_memories"),
            "new_session_turn_context": count("new_session_history", "new_session_memories"),
            "search_memory_tool": count("search_memory"),
        },
        "last_n_intact": sum(1 for a, b in zip(planted.last_turns, tail) if a == b),
        "compaction_markers_in_history": len(markers),
        "compacted_rows_back_in_history": sum(1 for m in turns if m.get("id") in compacted_ids),
        "per_fact": per_fact,
        # What a new session's turn recalls when it asks about the last
        # compacted fact.
        "new_session_memories_block_for_last_compacted_fact": new_session_memories_sample,
    }


@pytest.mark.parametrize("summary", sorted(CANNED_SUMMARIES))
async def test_a_reset_brings_back_what_compaction_kept(tmp_path, summary):
    """Plant the facts, compact, then reset twice on the same storage.

    * Compaction hands every compacted fact to the summarizer.
    * After a reset the last messages are intact, the summary is in the
      session's history once, and no compacted row is back in it.
    * The facts of the kept window are in the next turn's context whatever the
      summary said, and with a faithful summary so are all the others.
    * Compacted rows stay readable by ``search_memory`` (excluded, not deleted).
    * A second reset recovers exactly what the first did.
    """
    path = tmp_path / "agent" / "kestrel.db"
    path.parent.mkdir()
    model = CannedModel(CANNED_SUMMARIES[summary])

    first = await boot(path, model)
    planted = await plant_and_compact(first, model)
    await first.close()

    resets = []
    previous = first
    for _ in range(2):
        shell = await boot(path, model)
        assert shell.raw is not previous.raw and previous.closed, "a reset must boot new objects"
        assert shell.path == path, "a reset must reopen the same database file"
        resets.append(await measure_after_reset(shell, planted))
        await shell.close()
        previous = shell
    after, again = resets

    assert len(planted.summarizer_prompts) == 1
    missing = [f.value for f in COMPACTED_FACTS if f.value not in planted.summarizer_prompts[0]]
    assert not missing, f"compaction did not hand the summarizer {missing}"
    assert after["last_n_intact"] == PRESERVE_RECENT, (
        f"only {after['last_n_intact']} of the last {PRESERVE_RECENT} messages are intact")
    assert after["compaction_markers_in_history"] == 1, (
        "the compaction summary is not in the session's history after a reset")
    assert after["compacted_rows_back_in_history"] == 0, (
        "compacted rows are back in the turn's history after a reset")
    assert all(after["per_fact"][f.vault]["same_session_history"] for f in PRESERVED_FACTS), (
        "facts stated in the kept window are not in the next turn's history after a reset")
    if summary == "faithful":
        assert after["recovered"]["same_session_turn_context"] == K, (
            "the compaction summary's facts did not reach the next turn's context after a reset")
    assert after["recovered"]["search_memory_tool"] == K, (
        "compacted rows are not readable by search_memory after a reset")
    assert after == again, "a second reset recovered differently from the first"


# ---------------------------------------------------------------------------
# Freshness: a replaced decision
# ---------------------------------------------------------------------------

OLD_VALUE = "NORTH-GATE-41"
NEW_VALUE = "SOUTH-DOCK-17"
OLD_STATEMENT = f"We decided that the synthetic rendezvous point is {OLD_VALUE}."
NEW_STATEMENT = f"Change of plan: we decided that the synthetic rendezvous point is {NEW_VALUE}."
RENDEZVOUS_QUESTION = "Where is the synthetic rendezvous point?"
CANNED_RENDEZVOUS_REPLY = "I will go by the recorded rendezvous point. (canned assistant reply)"
#: Turns measured after the supersession. CONTEXT_HISTORY_LIMIT is 50 messages
#: and each turn adds two, so 24 turns is long enough to see the turn that
#: stated the old value leave the history window.
FRESHNESS_TURNS = 24
SURFACES = ("decision_recall", "turn_context_history", "turn_context_memories", "search_memory")


def _decision_with(rows: List[Dict[str, Any]], value: str) -> List[Dict[str, Any]]:
    return [r for r in rows if value in str((r.get("properties") or {}).get("text", ""))]


async def observe_turn(shell: Shell, session_id: str, new_id: str) -> Dict[str, Dict[str, bool]]:
    """Where the old and the new value surface for one turn asking the question.

    ``old_served`` says the old value is there at all. It is *marked* only
    where the record it appears in says it was superseded: a recalled decision
    whose ``superseded_by`` names the replacement ``new_id``, or a message
    whose own text says "superseded". Anywhere else it is ``old_unmarked``.
    """
    current = await recall_decisions(shell)
    context = await turn_context(shell, session_id, RENDEZVOUS_QUESTION)
    search = await shell.memory.search_memory(query="synthetic rendezvous point")
    assert search.status is ToolResultStatus.OK, search
    snippets = [str(hit.get("snippet", "")) for hit in search.data["results"]]

    def text_surface(texts: List[str]) -> Dict[str, bool]:
        return {
            "new": any(NEW_VALUE in t for t in texts),
            "old_served": any(OLD_VALUE in t for t in texts),
            "old_unmarked": any(OLD_VALUE in t and "superseded" not in t.lower() for t in texts),
        }

    return {
        "decision_recall": {
            "new": bool(_decision_with(current, NEW_VALUE)),
            "old_served": bool(_decision_with(current, OLD_VALUE)),
            "old_unmarked": any(
                (r.get("properties") or {}).get("superseded_by") != new_id
                for r in _decision_with(current, OLD_VALUE)),
        },
        "turn_context_history": text_surface(context["history"]),
        "turn_context_memories": text_surface([context["memories"]]),
        "search_memory": text_surface(snippets),
    }


def summarize(turns: List[Dict[str, Dict[str, bool]]]) -> Dict[str, Dict[str, Any]]:
    out = {}
    for surface in SURFACES:
        fresh = [t for t, seen in enumerate(turns, 1)
                 if seen[surface]["new"] and not seen[surface]["old_unmarked"]]
        out[surface] = {
            "turns_to_fresh": fresh[0] if fresh else None,
            "stale_unmarked_turns": sum(seen[surface]["old_unmarked"] for seen in turns),
            "stale_served_turns": sum(seen[surface]["old_served"] for seen in turns),
        }
    return out


@dataclass
class Freshness:
    after: Dict[str, Dict[str, Any]]
    after_reset: Dict[str, Dict[str, bool]]
    retired_marked_turns: int


async def run_freshness(tmp_path: Path) -> Freshness:
    """State a value, replace it, ``mark_superseded``, then watch T turns and one reset."""
    path = tmp_path / "agent" / "kestrel.db"
    path.parent.mkdir()
    model = CannedModel("unused: nothing is compacted here")
    shell = await boot(path, model)
    session_id = str(uuid.uuid4())
    await persist_turn(shell, session_id, OLD_STATEMENT, CANNED_ASSISTANT_REPLY)
    for filler in range(2):
        await persist_turn(shell, session_id, f"Synthetic filler turn {filler}: nothing to record.",
                           CANNED_ASSISTANT_REPLY)
    await persist_turn(shell, session_id, NEW_STATEMENT, CANNED_ASSISTANT_REPLY)

    decisions = await recall_decisions(shell)
    (old,), (new,) = _decision_with(decisions, OLD_VALUE), _decision_with(decisions, NEW_VALUE)
    # The canned model's tool call, in the turn that heard the change.
    superseded = await shell.memory.mark_superseded(
        old_id=old["node_id"], new_id=new["node_id"],
        reason="the user moved the synthetic rendezvous point")
    assert superseded.status is ToolResultStatus.OK, superseded

    turns, retired_marked = [], 0
    for _ in range(FRESHNESS_TURNS):
        turns.append(await observe_turn(shell, session_id, new["node_id"]))
        retired = _decision_with(await recall_decisions(shell, include_retired=True), OLD_VALUE)
        retired_marked += bool(retired) and all(
            (r.get("properties") or {}).get("superseded_by") == new["node_id"] for r in retired)
        await persist_turn(shell, session_id, RENDEZVOUS_QUESTION, CANNED_RENDEZVOUS_REPLY)
    await shell.close()

    rebooted = await boot(path, model)
    after_reset = await observe_turn(rebooted, session_id, new["node_id"])
    await rebooted.close()

    return Freshness(after=summarize(turns), after_reset=after_reset,
                     retired_marked_turns=retired_marked)


async def test_decision_recall_is_fresh_on_the_first_turn(tmp_path):
    """The canonical decision read serves the replacement from the next turn on.

    It never serves the old value unmarked, keeps it labelled for a retired
    read, and still does so after a reset.
    """
    run = await run_freshness(tmp_path)

    recall = run.after["decision_recall"]
    assert recall["turns_to_fresh"] == 1, f"decision recall not fresh on turn 1: {recall}"
    assert recall["stale_unmarked_turns"] == 0, (
        f"decision recall served the old value unmarked: {recall}")
    # The read's own contract: retired records are left out unless asked for.
    assert recall["stale_served_turns"] == 0, (
        f"a current decision read served the superseded decision: {recall}")
    assert run.retired_marked_turns == FRESHNESS_TURNS, (
        "a retired read did not label the old decision superseded_by the new one on every turn")
    assert run.after_reset["decision_recall"] == {
        "new": True, "old_served": False, "old_unmarked": False}, (
        "the supersession did not survive a reset")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Measured gap: mark_superseded marks only the decision node. The user "
        "turn that stated the old value is an ordinary conversation row with "
        "no supersession label, so the old value reaches the model unmarked "
        "through the turn's history until that row ages out of "
        "CONTEXT_HISTORY_LIMIT, and through lexical memory retrieval (the "
        "memories block) for as long as the row matches the question, "
        "after a reset too."
    ),
)
async def test_turn_context_never_carries_the_old_value_unmarked(tmp_path):
    """The context the model is sent each turn never shows the old value as current."""
    run = await run_freshness(tmp_path)

    for surface in ("turn_context_history", "turn_context_memories"):
        assert run.after[surface]["stale_unmarked_turns"] == 0, (
            f"{surface}: the superseded value reached the model unmarked on "
            f"{run.after[surface]['stale_unmarked_turns']} of {FRESHNESS_TURNS} turns")
        assert not run.after_reset[surface]["old_unmarked"], (
            f"{surface}: the superseded value reached the model unmarked after a reset")
