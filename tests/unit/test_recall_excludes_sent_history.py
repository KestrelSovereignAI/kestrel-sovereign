"""Recall leaves out the rows the turn's own history already sends.

Memory retrieval is not scoped by session, so a row in the history window could
be recalled as well and shown twice. The planner names the rows it sends in
full, and retrieval leaves exactly those out: a row pruned or cut from the
window can still be recalled, and an unknown window excludes nothing.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from kestrel_sovereign.agent.context_manager import (
    CONTEXT_HISTORY_LIMIT, ContextManager, load_context_history,
)
from kestrel_sovereign.agent.context_stages import (
    ContextAssembly,
    ContextBuildMode,
    build_memory_section,
)
from kestrel_sovereign.agent.token_budget import create_budget
from kestrel_sovereign.agent.token_counter import _discovered_context_limits
from tests.unit.test_continuity_sent_form_follow_ups import asks_for, booted

FACT = "Synthetic vault amber uses code AMB-4417."
CODE = "AMB-4417"


@pytest.fixture
async def chat(tmp_path):
    async with booted(tmp_path / "kestrel.db", str(uuid.uuid4())) as opened:
        yield opened


async def say(chat, text: str, session_id: str | None = None, role: str = "assistant") -> int:
    await chat.privacy_agent.add_conversation(
        role, text, session_id=session_id or chat.session_id)
    return (await chat.stored_rows())[-1][0]


async def plan(chat, query: str, **kwargs):
    history = await load_context_history(
        chat.privacy_agent.get_conversation_history, session_id=chat.session_id)
    return await chat.manager.build_context_plan(
        query=query, constitution="Synthetic constitution.", include_rag=False,
        conversation_history=history, session_id=chat.session_id,
        mode=ContextBuildMode.DRY_RUN, **kwargs)


def sent_history(assembly) -> str:
    return "\n".join(m["content"] for m in assembly.formatted_history)


def spy(chat, monkeypatch) -> list[set[int]]:
    """The ids each retrieval was told to leave out."""
    calls: list[set[int]] = []
    real = chat.manager.memory_manager.retrieve_memories

    async def retrieve_memories(**kwargs):
        calls.append(set(kwargs.get("exclude_ids") or ()))
        return await real(**kwargs)

    monkeypatch.setattr(chat.manager.memory_manager, "retrieve_memories", retrieve_memories)
    return calls


def small_window(chat, monkeypatch) -> None:
    """A model whose history slice a few long rows overflow."""
    monkeypatch.setitem(_discovered_context_limits, "gpt-4", 8_192)
    chat.manager = ContextManager(
        storage=chat.manager.storage, model="gpt-4", agent_id=chat.manager.agent_id,
        consolidator=chat.manager.consolidator, memory_retriever=chat.manager.memory_retriever)


async def test_a_row_in_the_sent_window_appears_once(chat):
    await say(chat, FACT)
    other = "Synthetic vault amber is opened with a code by two people."
    await say(chat, other, session_id=str(uuid.uuid4()))

    assembly = (await plan(chat, asks_for("amber"))).assembly

    assert sent_history(assembly).count(CODE) == 1
    assert CODE not in assembly.dynamic_user_context
    assert other in assembly.dynamic_user_context, "other sessions are still recalled"


async def test_a_row_pruned_from_the_window_is_still_recalled(chat, monkeypatch):
    small_window(chat, monkeypatch)
    fact = await say(chat, FACT)
    for n in range(8):
        await say(chat, f"Filler {n}: " + "routine logistics talk about nothing. " * 120,
                  role=("user", "assistant")[n % 2])
    excluded = spy(chat, monkeypatch)

    assembly = (await plan(chat, asks_for("amber"))).assembly

    assert assembly.formatted_history and CODE not in sent_history(assembly)
    assert CODE in assembly.dynamic_user_context
    assert len(excluded) == 1, "the estimate already left the pruned row alone"
    assert excluded[0] and fact not in excluded[0]


async def test_a_reply_detached_by_loading_can_still_be_recalled(chat):
    await say(chat, "An earlier question.", role="user")
    fact = await say(chat, FACT)
    for n in range(CONTEXT_HISTORY_LIMIT - 1):
        await chat.privacy_agent.add_conversation(
            ("user", "assistant")[n % 2], f"Local row {n}", session_id=chat.session_id)

    built = await plan(chat, asks_for("amber"))
    assert CODE not in sent_history(built.assembly)
    assert CODE in built.assembly.dynamic_user_context
    assert built.sections["history"].details["messages_omitted_at_load"] == 1
    assert built.pruned_span is None
    assert built.salvage_requirement is None
    assert fact not in built.assembly.sent_row_ids
    assert fact in built.memory_access_ids


async def test_a_row_cut_to_fit_the_window_is_still_recalled(chat, monkeypatch):
    """A row sent in part is not held by the history."""
    cut = await say(chat, FACT + " routine logistics talk about nothing." * 4500)
    excluded = spy(chat, monkeypatch)
    assembly = (await plan(chat, asks_for("amber"))).assembly
    assert "[truncated" in sent_history(assembly)
    assert cut not in excluded[-1]


async def test_an_unknown_window_excludes_nothing(chat, monkeypatch):
    await say(chat, FACT)
    excluded = spy(chat, monkeypatch)
    attempt = SimpleNamespace(
        vendor="synthetic", model="synthetic-unknown", budget_model="auto", provisional_model=True)
    assembly = (await plan(chat, asks_for("amber"), model_attempt=attempt)).assembly
    assert excluded == [set()]
    assert CODE in sent_history(assembly) and CODE in assembly.dynamic_user_context


async def test_the_planner_passes_exactly_the_ids_of_the_window_it_sends(chat, monkeypatch):
    small_window(chat, monkeypatch)
    ids = [await say(chat, f"Row {n}: " + "routine logistics talk about nothing. " * 60,
                     role=("user", "assistant")[n % 2]) for n in range(12)]
    excluded = spy(chat, monkeypatch)
    assembly = (await plan(chat, "Please describe the routine logistics talk.")).assembly
    sent = {i for n, i in enumerate(ids) if f"Row {n}:" in sent_history(assembly)}
    assert 0 < len(sent) < len(ids)
    # A row at the window's edge may be sent in part, which does not count as held.
    whole = {row.row_id for row in assembly.formatted_history if row.row_id is not None}
    assert whole and whole <= sent and len(sent - whole) <= 1
    assert excluded[-1] <= whole
    if excluded[-1] != whole:
        shown = {i for n, i in enumerate(ids) if f"Row {n}:" in assembly.dynamic_user_context}
        assert not shown & whole


@pytest.mark.parametrize("wrong", ["too few", "too many"])
async def test_a_wrong_window_estimate_is_corrected_from_the_window_sent(chat, monkeypatch, wrong):
    """History is fitted after recall, so the first exclusion is an estimate."""
    held = await say(chat, FACT)
    elsewhere = await say(chat, "Synthetic vault amber also has backup code BAK-7.",
                          session_id=str(uuid.uuid4()))
    estimate = frozenset() if wrong == "too few" else frozenset({held, elsewhere})
    monkeypatch.setattr(chat.manager, "_estimate_sent_rows", lambda *a, **k: estimate)
    excluded = spy(chat, monkeypatch)

    built = await plan(chat, asks_for("amber"))

    assert excluded == [set(estimate), {held}]
    context = built.assembly.dynamic_user_context
    assert CODE not in context and "BAK-7" in context
    assert built.memory_access_ids == (elsewhere,)
    assert built.sections["memories"].items == 1
    assert context.count("<memories>") == 1
    assert built.total_tokens <= built.total_budget


async def test_the_correction_can_leave_nothing_to_recall(chat, monkeypatch):
    await say(chat, FACT)
    monkeypatch.setattr(chat.manager, "_estimate_sent_rows", lambda *a, **k: frozenset())
    built = await plan(chat, asks_for("amber"))
    assert built.assembly.dynamic_user_context == "" and built.memory_access_ids == ()
    assert not built.sections["memories"].included and built.assembly.memory_count == 0


async def test_excluded_rows_do_not_use_up_the_retrieval_limit(chat):
    retriever = chat.manager.memory_retriever
    ids = [await say(chat, f"Synthetic vault amber note {n} code.") for n in range(6)]
    query = "synthetic vault amber note code"
    found = await retriever.retrieve(query, chat.manager.agent_id, limit=2, read_only=True)
    top = {row["id"] for row in found}
    assert len(top) == 2
    rest = await retriever.retrieve(
        query, chat.manager.agent_id, limit=6, read_only=True, exclude_ids=top)
    assert {row["id"] for row in rest} == set(ids) - top


async def test_naming_the_session_still_excludes_nothing(chat):
    """``session_id`` stays span attribution (#2940); only ``exclude_ids`` selects."""
    fact = await say(chat, FACT)
    found = await chat.manager.memory_retriever.retrieve(
        asks_for("amber"), chat.manager.agent_id, read_only=True, session_id=chat.session_id)
    assert fact in {row["id"] for row in found}


async def test_a_failed_correction_keeps_the_first_block(chat, monkeypatch):
    """A row shown twice is better than one lost."""
    await say(chat, FACT)
    monkeypatch.setattr(chat.manager, "_estimate_sent_rows", lambda *a, **k: frozenset())
    real = chat.manager.memory_manager.retrieve_memories

    async def retrieve_memories(**kwargs):
        if kwargs.get("exclude_ids"):
            raise ConnectionError("synthetic outage")
        return await real(**kwargs)

    monkeypatch.setattr(chat.manager.memory_manager, "retrieve_memories", retrieve_memories)
    built = await plan(chat, asks_for("amber"))
    assert CODE in built.assembly.dynamic_user_context and built.sections["memories"].included
    assert any("synthetic outage" in warning for warning in built.warnings)


async def test_a_cleared_tool_result_does_not_count_as_held(chat):
    rows = [{"id": n, "role": "tool", "content": f"tool output {n}", "metadata": {}}
            for n in range(1, 12)]
    chat.manager._microcompact_tool_results(rows)
    sent = chat.manager.context_builder.format_conversation_history(rows)
    held = {message.row_id for message in sent} - {None}
    assert held == {row["id"] for row in rows if not row["content"].startswith("{")}
    assert 0 < len(held) < len(rows)


async def test_a_vector_hit_outside_the_seed_rows_is_excluded_too(chat, monkeypatch):
    """Older vector hits are loaded by id after the other candidates are merged."""
    retriever = chat.manager.memory_retriever
    ids = [await say(chat, f"Synthetic vault amber note {n}.") for n in range(2)]
    loaded: list[int] = []
    load = retriever.conversations.get_messages_by_ids

    async def nothing(*_args, **_kwargs):
        return []

    async def embedded(*_args, **_kwargs):
        return [1.0]

    async def similar(**_kwargs):
        return {str(row_id): 0.99 for row_id in ids}

    async def load_recorded(row_ids):
        loaded.extend(row_ids)
        return await load(row_ids)

    for source in ("get_conversation_history", "get_salient_memory_candidates",
                   "get_lexical_memory_candidates"):
        monkeypatch.setattr(retriever.conversations, source, nothing)
    monkeypatch.setattr(retriever.conversations, "get_messages_by_ids", load_recorded)
    monkeypatch.setattr(retriever, "_embed_query", embedded)
    monkeypatch.setattr(retriever, "_semantic_similarities_via_vector_backend", similar)
    monkeypatch.setattr(retriever, "_answerability_required", lambda: False)
    seed = {"id": 10_000, "role": "assistant", "content": "seed", "metadata": {}}

    async def seeded(*_args, **_kwargs):
        return [seed]

    monkeypatch.setattr(retriever.conversations, "get_conversation_history", seeded)
    found = await retriever.retrieve(
        "synthetic vault amber note", chat.manager.agent_id, read_only=True,
        exclude_ids={ids[0]})
    assert loaded == [ids[1]] and {row["id"] for row in found} == {ids[1]}


@pytest.mark.parametrize("first_tokens, spare, room", [(None, 10, 0), (None, 140, 100), (50, 0, 50)])
async def test_the_corrected_block_cannot_push_history_out(chat, first_tokens, spare, room):
    """It may use what the first block used and what the payload has spare, no more."""
    budget = create_budget("gpt-4", elastic=True)
    assembly, first = ContextAssembly(), None
    if first_tokens:
        first = build_memory_section("first", lambda _text: first_tokens)
        chat.manager._commit_dynamic_section(assembly, budget, first)
    asked = {}

    async def recall(**kwargs):
        asked.update(kwargs)

    await chat.manager._recall_again(
        recall, assembly, budget, first, frozenset({7}),
        slice_tokens=budget.memories, spare_tokens=spare)
    assert asked == {"max_tokens": room, "exclude_ids": frozenset({7})}
    assert assembly.dynamic_blocks == [] and budget.allocations["memories"].used == 0
