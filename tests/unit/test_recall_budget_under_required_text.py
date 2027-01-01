"""Recall keeps its share when required text and tool schemas are large (#4802).

Some of the system prompt is never dropped, and the tool schemas share the same
window. When they need more than their own share, the budget takes the rest
from the other sections. Recall used to pay before history did, whatever
history needed: with a short history and most of the window unused, it was
offered nothing, and a fact stated in an earlier session went unrecalled.

Each case plans the real context with real storage and the real retriever, for
the 32,768-token default window, as the issue measured it.
"""

from __future__ import annotations

import logging
import re
import uuid
from types import SimpleNamespace

import pytest

from kestrel_sovereign.agent.context_builder import ContextBuilder, _count_tool_schema_tokens
from kestrel_sovereign.agent.context_manager import ContextManager, load_context_history
from kestrel_sovereign.agent.context_stages import (
    ContextAssembly, SectionDestination, SectionResult, SectionStatus, build_memory_section,
    build_rag_section,
)
from kestrel_sovereign.agent.memory_manager import RetrievedMemoryBlock
from kestrel_sovereign.agent.token_budget import ElasticTokenBudget, create_budget
from kestrel_sovereign.agent.token_counter import _discovered_context_limits
from kestrel_sovereign.security.input_guardrails import wrap_user_input
from tests.unit.test_continuity_sent_form_follow_ups import asks_for
from tests.unit.test_pinned_summary_slot import (  # noqa: F401 (fixture)
    add_messages, add_summary, chat, live_message, served, stored_history, words,
)
from tests.unit.test_replay_without_retrieved_context import long_summary, question

CODE = "AMB-4417"
STATED = f"Synthetic vault amber uses code {CODE}."

#: Required system text with no tools (the issue's first table), then tool
#: schemas beside required text at 15% (its second table). Shares of the budget.
SYSTEM_SHARES = (0.15, 0.3, 0.35, 0.4, 0.5)
TOOL_SHARES = (0.1, 0.2, 0.25, 0.35)
MESSAGES = (8, 20, 32)


async def state_the_fact_elsewhere(chat) -> int:  # noqa: F811
    """The fact, stated in an earlier session as both reply writers store a turn.

    Returns the row that states it.
    """
    earlier = str(uuid.uuid4())
    await chat.privacy_agent.add_conversation(
        "user", wrap_user_input(STATED), session_id=earlier,
        metadata={"sent_form": True}, rendered_content=wrap_user_input(STATED))
    stated = (await chat.stored_rows())[-1][0]
    await chat.privacy_agent.add_conversation("assistant", "Noted.", session_id=earlier)
    return stated


def tool_schemas(chat, share: float) -> list:  # noqa: F811
    """One tool whose schema is about ``share`` of the payload budget."""
    total = create_budget(chat.manager.model, elastic=True).total_budget
    sentence = "Synthetic tool guidance for this test agent. "
    tools = [{"name": "synthetic_tool", "description": "", "parameters": {"type": "object"}}]
    base = _count_tool_schema_tokens(chat.manager.counter, tools)
    per_sentence = (
        _count_tool_schema_tokens(chat.manager.counter, [dict(tools[0], description=sentence * 100)])
        - base) / 100
    tools[0]["description"] = sentence * int((total * share - base) / per_sentence)
    return tools


def offered_to_recall(chat, monkeypatch) -> list:  # noqa: F811
    """What each retrieval of this plan was offered."""
    offered = []
    real = chat.manager.memory_manager.retrieve_memories

    async def retrieve(**kwargs):
        offered.append(kwargs["max_tokens"])
        return await real(**kwargs)

    monkeypatch.setattr(chat.manager.memory_manager, "retrieve_memories", retrieve)
    return offered


CASES = [
    pytest.param(system, 0.0, messages, id=f"system-{system:.0%}-{messages}-messages")
    for system in SYSTEM_SHARES for messages in MESSAGES
] + [
    pytest.param(0.15, tools, messages, id=f"tools-{tools:.0%}-{messages}-messages")
    for tools in TOOL_SHARES for messages in MESSAGES
]


@pytest.mark.parametrize("system, tools, messages", CASES)
async def test_a_fact_from_an_earlier_session_reaches_the_context(
    chat, monkeypatch, system, tools, messages,  # noqa: F811
):
    """And the whole short history is sent beside it."""
    await state_the_fact_elsewhere(chat)
    await add_messages(chat, [f"Synthetic filler item {n}." for n in range(messages)])
    chat.constitution = words(chat, system)
    offered = offered_to_recall(chat, monkeypatch)

    assembly = await chat.plan(asks_for("amber"), tools=tool_schemas(chat, tools) if tools else None)
    planned = chat.built

    assert not planned.degraded_mode
    assert planned.total_tokens <= planned.total_budget
    assert CODE in assembly.dynamic_user_context, f"recall was offered {offered}"
    assert planned.sections["memories"].status is SectionStatus.INCLUDED
    assert len(assembly.formatted_history) == messages


async def test_the_live_prompt_path_recalls_the_fact(chat, monkeypatch):  # noqa: F811
    """``build_context`` plans, commits and renders: the recalled row is rehearsed."""
    fact_row = await state_the_fact_elsewhere(chat)
    await add_messages(chat, [f"Synthetic filler item {n}." for n in range(8)])
    offered = offered_to_recall(chat, monkeypatch)
    history = await load_context_history(
        chat.privacy_agent.get_conversation_history, session_id=chat.session_id)
    accessed = []
    real = chat.manager.memory_retriever.record_accesses

    async def record_accesses(ids, agent_id):
        accessed.extend(ids)
        return await real(ids, agent_id)

    monkeypatch.setattr(chat.manager.memory_retriever, "record_accesses", record_accesses)

    result = await chat.manager.build_context(
        query=asks_for("amber"), constitution=words(chat, 0.5), include_rag=False,
        conversation_history=history, session_id=chat.session_id)

    assert not result.degraded_mode
    assert CODE in result.dynamic_user_context, f"recall was offered {offered}"
    assert offered == [create_budget(chat.manager.model, 8, elastic=True).memories]
    assert fact_row in accessed
    assert len(result.messages) == 8


def known_window(chat, monkeypatch) -> None:  # noqa: F811
    """The default window, known: only then does a plan report its history (#4800)."""
    monkeypatch.setitem(_discovered_context_limits, chat.manager.model, 32_768)


def without_the_loan(monkeypatch) -> None:
    """Plan as before #4802: what the floor and the tool reserve took, recall lost."""
    monkeypatch.setattr(ElasticTokenBudget, "restore_share", lambda *_args, **_kwargs: 0)


def fill_recall(chat, monkeypatch) -> dict:  # noqa: F811
    """Recall that returns the returned dict's ``share`` of what it is offered.

    Exactly that share, so a full block leaves no margin beside the wrapper.
    """
    count, filled = chat.manager.counter.count, {"share": 0.0, "offered": []}

    async def recall(_budget, *_args, max_tokens, **_options):
        filled["offered"].append(max_tokens)
        tokens = int(max_tokens * filled["share"])
        if tokens <= 0:
            return None
        block = build_memory_section(" a" * tokens, count)
        assert block.tokens == tokens, "the filler must cost exactly what it is offered"
        return block

    monkeypatch.setattr(chat.manager, "_produce_memories", recall)
    return filled


#: Older messages, each this share of the budget: a history that fills the
#: window in every budget tier, and one the anchor keeps whole.
FULL = {8: 0.1, 24: 0.03, 40: 0.012}


@pytest.mark.parametrize("system", [0.15, 0.35, 0.5])
@pytest.mark.parametrize("messages", FULL)
async def test_a_history_that_fills_the_window_keeps_what_it_kept(
    chat, monkeypatch, system, messages,  # noqa: F811
):
    """History that needs its budget keeps its priority over recall.

    The plan reports the history allocation it reported before, which a
    fresh Codex thread is sized against (#4800).
    """
    known_window(chat, monkeypatch)
    await state_the_fact_elsewhere(chat)
    await add_messages(chat, [f"older {n} " + words(chat, FULL[messages]) for n in range(messages)])
    chat.constitution = words(chat, system)
    query = asks_for("amber")

    fixed = await chat.plan(query)
    fixed_plan = chat.built
    with monkeypatch.context() as before:
        without_the_loan(before)
        old = await chat.plan(query)
        old_plan = chat.built

    assert len(fixed.formatted_history) < messages, "the history must fill the window"
    assert not fixed_plan.degraded_mode and fixed_plan.total_tokens <= fixed_plan.total_budget
    assert fixed.messages == old.messages
    assert fixed_plan.history_plan is not None
    assert fixed_plan.history_plan == old_plan.history_plan


@pytest.mark.parametrize("messages, older", [(8, 0.002), (24, 0.03)], ids=["whole", "anchored"])
async def test_what_recall_returns_never_moves_the_history(
    chat, monkeypatch, messages, older,  # noqa: F811
):
    """Over several turns. Recall is offered the same, and the history is what it was.

    A history the anchor cuts needs its whole slice, and lends recall nothing.
    """
    known_window(chat, monkeypatch)
    await add_messages(chat, [f"older {n} " + words(chat, older) for n in range(messages)])
    chat.constitution = words(chat, 0.5)
    filled = fill_recall(chat, monkeypatch)
    sent = []
    for turn in range(1, 4):
        plans = []
        for share in (0.0, 1.0, 0.5):
            filled["share"], filled["offered"] = share, []
            plans.append((await chat.plan(question(turn)), filled["offered"], chat.built))
        filled["offered"] = []
        with monkeypatch.context() as before:
            without_the_loan(before)
            old = await chat.plan(question(turn))
        old_plan, offered_before = chat.built, filled["offered"]
        (assembly, offered, planned), *others = plans
        assert planned.history_plan is not None
        assert planned.history_plan == old_plan.history_plan
        if messages == 8:
            assert offered and offered[0] > 1_500, "recall must be offered its share back"
        else:
            assert offered == offered_before, "a history the anchor cuts lends nothing"
        for other, other_offered, other_plan in others:
            assert other_offered == offered
            assert other.messages == assembly.messages
            assert other_plan.history_plan == planned.history_plan
        assert assembly.messages == old.messages
        sent.append(assembly.messages)
        await chat.turn(question(turn))
    if messages == 8:
        assert all(len(history) == messages + 2 * n for n, history in enumerate(sent))
        for earlier, later in zip(sent, sent[1:]):
            assert later[:len(earlier)] == earlier, "a history sent whole stays one prefix"
    else:
        assert all(len(history) < messages for history in sent), "the anchor must cut"


async def test_rows_found_that_do_not_fit_are_reported_as_that(chat, monkeypatch, caplog):  # noqa: F811
    """Not as "no relevant memories", in the plan's reason and in a log line."""
    await state_the_fact_elsewhere(chat)
    await add_messages(chat, [f"older {n} " + words(chat, 0.1) for n in range(8)])
    chat.constitution = words(chat, 0.5)
    offered = offered_to_recall(chat, monkeypatch)

    with caplog.at_level(logging.WARNING, logger="kestrel_sovereign.agent.memory_manager"):
        assembly = await chat.plan(asks_for("amber"))

    memories = chat.built.sections["memories"]
    assert offered == [0], "a history that fills the window leaves recall nothing"
    assert CODE not in assembly.dynamic_user_context
    assert memories.status is SectionStatus.EXCLUDED
    assert re.fullmatch(
        r"\d+ relevant memor(y|ies) found, and none fit the 0-token recall budget", memories.reason)
    assert memories.details["left_out_for_size"] >= 1
    assert memories.details["offered_tokens"] == 0
    assert "none fit its 0-token budget" in caplog.text


@pytest.mark.parametrize("shown, left_out", [
    ("", 1), ("", 3), (f"--- RELEVANT MEMORIES ---\nUser: {STATED}\n---", 2),
], ids=["one-found-none-fit", "three-found-none-fit", "some-left-out-beside-shown"])
async def test_the_plan_counts_what_recall_left_out_for_size(
    chat, monkeypatch, shown, left_out,  # noqa: F811
):
    """Rows left out for size are counted in the plan, whether or not any showed."""
    await add_messages(chat, [f"Synthetic filler item {n}." for n in range(8)])
    offered = []

    async def retrieve(**kwargs):
        offered.append(kwargs["max_tokens"])
        return RetrievedMemoryBlock(text=shown, message_ids=(), left_out=left_out)

    monkeypatch.setattr(chat.manager.memory_manager, "retrieve_memories", retrieve)
    assembly = await chat.plan(asks_for("amber"))

    memories = chat.built.sections["memories"]
    assert memories.details["left_out_for_size"] == left_out
    if shown:
        assert memories.status is SectionStatus.INCLUDED
        assert CODE in assembly.dynamic_user_context
        return
    noun = "memory" if left_out == 1 else "memories"
    assert memories.status is SectionStatus.EXCLUDED
    assert memories.reason == (
        f"{left_out} relevant {noun} found, and none fit the {offered[0]}-token recall budget")
    assert memories.details["offered_tokens"] == offered[0] > 0
    assert "RELEVANT MEMORIES" not in assembly.dynamic_user_context
    assert chat.built.budget_summary["allocations"]["memories"]["used"] == 0


@pytest.mark.parametrize("first_tokens", [None, 50], ids=["nothing-shown", "block-shown"])
async def test_a_corrected_recall_whose_rows_do_not_fit_inserts_nothing(
    chat, first_tokens,  # noqa: F811
):
    """Found rows that fit nothing leave no block behind, and no charge."""
    budget = create_budget("gpt-4", elastic=True)
    assembly, first = ContextAssembly(), None
    if first_tokens:
        first = build_memory_section("first", lambda _text: first_tokens)
        chat.manager._commit_dynamic_section(assembly, budget, first)
    too_big = SectionResult(
        name="memories", destination=SectionDestination.DYNAMIC,
        metadata={"left_out_for_size": 2, "offered_tokens": first_tokens or 0})

    async def recall(**_kwargs):
        return too_big

    again = await chat.manager._recall_again(
        recall, assembly, budget, first, frozenset({7}),
        slice_tokens=budget.memories, spare_tokens=0)

    assert again is too_big and not again.committed
    assert assembly.dynamic_blocks == [] and assembly.memory_count == 0
    assert budget.allocations["memories"].used == 0


@pytest.mark.parametrize("oversized", [False, True], ids=["ordinary", "over-the-message-cap"])
async def test_all_that_history_spares_can_go_and_it_is_still_sent_whole(
    chat, monkeypatch, oversized,  # noqa: F811
):
    """Counted as the anchor counts it and as the formatter sends it, whichever is more.

    A message over the per-message cap is sent shorter than the anchor counts it.
    """
    model = "synthetic-wide-window"
    monkeypatch.setitem(_discovered_context_limits, model, 131_072)
    chat.manager = ContextManager(
        storage=chat.manager.storage, model=model, agent_id=chat.manager.agent_id,
        consolidator=chat.manager.consolidator, memory_retriever=chat.manager.memory_retriever)
    manager = chat.manager
    texts = [f"Synthetic filler item {n}." for n in range(8)]
    if oversized:
        texts[2] = "Synthetic pasted log line. " * 4_000
        assert manager.counter.count(texts[2]) > ContextBuilder.MAX_MESSAGE_TOKENS
    await add_messages(chat, texts)
    history = list(await load_context_history(
        chat.privacy_agent.get_conversation_history, session_id=chat.session_id))
    total = manager._planning_budget(0, mandatory_system_tokens=0, tools_tokens=0).total_budget
    budget = manager._planning_budget(
        len(history), mandatory_system_tokens=int(total * 0.5), tools_tokens=0)
    assert budget.elastic_pool == 0

    spare = manager._recall_loan_room(
        ContextAssembly(), budget, history, query=FOLLOW_UP_QUESTION, tools_tokens=0)
    assert 0 < spare < budget.history
    assert budget.fund("memories", spare, source="history", slack=False) == spare
    assembly = ContextAssembly()
    manager._apply_history(assembly, budget, history)

    assert manager._lumpy_anchor(history, budget.history) == 0
    whole = manager.context_builder.format_conversation_history(history=history, max_tokens=None)
    assert [m["content"] for m in assembly.formatted_history] == [m["content"] for m in whole]
    assert not assembly.warnings


@pytest.mark.parametrize("system, left, documents", [
    (0.5, 800, False), (0.5, 1_400, False), (0.5, 2_000, False),
    (0.32, 1_000, False), (0.35, 1_200, True),
], ids=["800-left", "1400-left", "2000-left", "recall-keeps-part-of-its-slice",
        "documents-fill-the-slack"])
async def test_a_block_that_fills_the_loan_never_pushes_history_out(
    chat, monkeypatch, system, left, documents,  # noqa: F811
):
    """History is left this much short of its slice, and recall fills all it is lent.

    Not from the plan, and not from the prompt the serving step sends. What
    recall still has of its slice, and documents that fill all of the released
    slack, are beside the loan, not paid from it.
    """
    known_window(chat, monkeypatch)
    rows = stored_history(chat, monkeypatch)
    rows.extend({"role": ("user", "assistant")[n % 2], "content": f"Synthetic item {n}."}
                for n in range(8))
    chat.constitution = words(chat, system)
    if documents:
        async def fill_the_slack(budget, *_args, **_options):
            return build_rag_section(
                " a" * budget.effective_budget("rag"), chat.manager.counter.count)

        monkeypatch.setattr(chat.manager, "_produce_rag", fill_the_slack)
    await chat.plan(FOLLOW_UP_QUESTION)
    ceiling = chat.built.history_plan.history_allocation
    count = chat.manager.counter.count_messages
    rows[-1]["content"] += " word" * (
        ceiling - left - count(chat.manager.context_builder.format_conversation_history(rows)))
    filled = fill_recall(chat, monkeypatch)
    filled["share"] = 1.0

    assembly = await chat.plan(FOLLOW_UP_QUESTION)
    planned = chat.built

    (offered,) = filled["offered"]
    assert 0 < offered < create_budget(chat.manager.model, 8, elastic=True).memories
    assert planned.sections["memories"].included
    assert planned.sections["rag"].included is documents
    assert len(assembly.formatted_history) == 8
    assert planned.total_tokens <= planned.total_budget
    assert not any("pruning" in warning or "pre-trimmed" in warning for warning in assembly.warnings)
    live = live_message(FOLLOW_UP_QUESTION, assembly.dynamic_user_context)
    prepared, _ = await served(monkeypatch, planned, live, security=True)
    assert len(prepared.messages) == 2 + 8, "the serving step dropped history"


def short_rows(count: int) -> list:
    return [{"role": ("user", "assistant")[n % 2], "content": f"Synthetic item {n}.", "id": 1000 + n}
            for n in range(count)]


async def test_a_latest_exchange_over_the_slice_keeps_the_slack_it_needs(chat, monkeypatch):  # noqa: F811
    """The anchor cuts the question, and the clip and reply need released slack (#4802 review)."""
    known_window(chat, monkeypatch)
    rows = stored_history(chat, monkeypatch)
    rows.extend(short_rows(40))
    chat.constitution = words(chat, 0.35)

    async def episodes(**_options):
        return [{"id": 1}]

    builder = chat.manager.context_builder
    monkeypatch.setattr(builder, "get_episodes_for_context", episodes)
    monkeypatch.setattr(builder, "format_episodes_for_context", lambda _rows: words(chat, 0.30))
    filled = fill_recall(chat, monkeypatch)
    filled["share"] = 1.0
    with monkeypatch.context() as before:
        without_the_loan(before)
        await chat.plan(FOLLOW_UP_QUESTION)
        rows[-1]["content"] = "reply" + " word" * (chat.built.history_plan.history_allocation + 370)
        old = await chat.plan(FOLLOW_UP_QUESTION)
    assert [m["role"] for m in old.messages] == ["user", "assistant"], "the clip and the reply"

    new = await chat.plan(FOLLOW_UP_QUESTION)

    assert new.messages == old.messages, f"recall was offered {filled['offered']}"


@pytest.mark.parametrize("security, left", [(False, 1_000), (True, 1_200)],
                         ids=["live-message", "and-security-addendum"])
async def test_a_full_recall_leaves_the_served_prompt_its_history(
    chat, monkeypatch, security, left,  # noqa: F811
):
    """The serving step adds what no section budget holds (#4802 review).

    History is left room for that and a small loan.
    """
    known_window(chat, monkeypatch)
    rows = stored_history(chat, monkeypatch)
    rows.extend(short_rows(8))
    chat.constitution = words(chat, 0.5)
    query = FOLLOW_UP_QUESTION + " word" * 300
    await chat.plan(query)
    count = chat.manager.counter.count_messages
    rows[-1]["content"] += " word" * (
        chat.built.history_plan.history_allocation - left
        - count(chat.manager.context_builder.format_conversation_history(rows)))
    filled = fill_recall(chat, monkeypatch)
    filled["share"] = 1.0

    async def sent_of_the_history() -> int:
        assembly = await chat.plan(query)
        assert len(assembly.formatted_history) == 8, "the plan keeps all of it"
        live = live_message(query, assembly.dynamic_user_context)
        prepared, _ = await served(monkeypatch, chat.built, live, security=security)
        return len(prepared.messages) - 2

    with monkeypatch.context() as before:
        without_the_loan(before)
        assert await sent_of_the_history() == 8, "it was all sent before the loan"
    assert await sent_of_the_history() == 8
    before_the_loan, lent = filled["offered"]
    assert lent > before_the_loan, "recall must borrow some of it"


@pytest.mark.parametrize("addition", ["extension_prefix", "live_suffix"])
async def test_recall_leaves_room_for_the_serving_snapshot(chat, monkeypatch, addition):  # noqa: F811
    monkeypatch.setattr("kestrel_sovereign.agent.context_manager.is_durable_salvage_enabled",
                        lambda: False)
    known_window(chat, monkeypatch)
    rows = stored_history(chat, monkeypatch)
    rows.extend(short_rows(8))
    chat.constitution = words(chat, 0.5)
    query = FOLLOW_UP_QUESTION + " word" * 300
    await chat.plan(query)
    manager = chat.manager
    count = manager.counter.count_messages
    rows[-1]["content"] += " word" * (
        chat.built.history_plan.history_allocation - 1_200
        - count(manager.context_builder.format_conversation_history(rows)))
    filled = fill_recall(chat, monkeypatch)
    filled["share"] = 1.0
    snapshot = {addition: "\nServing addition" + " word" * 150 + "\n"}

    async def prompt():
        assembly = await chat.plan(query, **snapshot)
        live = live_message(query, assembly.dynamic_user_context)
        live["content"] += snapshot.get("live_suffix", "")
        prepared, _ = await served(
            monkeypatch, chat.built, live, security=True,
            prefix=snapshot.get("extension_prefix", ""))
        return prepared.messages

    with monkeypatch.context() as before:
        without_the_loan(before)
        baseline = await prompt()
    assert len(baseline[1:-1]) == 8, "the serving additions fit before the loan"
    sent = await prompt()

    assert filled["offered"][-1] > filled["offered"][0], "recall should still borrow"
    assert sent[1:-1] == baseline[1:-1], f"{addition} displaced history after recall borrowed"


async def test_a_full_recall_beside_a_pinned_summary_leaves_the_served_prompt_whole(
    chat, monkeypatch,  # noqa: F811
):
    """The pinned summary is sent too: its tokens are no room for recall."""
    known_window(chat, monkeypatch)
    await add_summary(chat, STATED + long_summary() * 5)
    await chat.turn(asks_for("amber"))
    await add_messages(chat, [f"Synthetic filler item {n}." for n in range(4)])
    chat.constitution = words(chat, 0.5)
    with monkeypatch.context() as before:
        without_the_loan(before)
        planned = await chat.plan(FOLLOW_UP_QUESTION)
    assert planned.pinned_summary is not None and "[cut:" in planned.pinned_summary["content"]
    count = chat.manager.counter.count_messages
    pad = chat.built.history_plan.history_allocation - 1_200 - count(planned.formatted_history)
    await add_messages(chat, ["Synthetic long note." + " word" * pad, "Noted."])
    filled = fill_recall(chat, monkeypatch)
    filled["share"] = 1.0

    async def sent() -> list:
        assembly = await chat.plan(FOLLOW_UP_QUESTION)
        assert assembly.pinned_summary is not None and len(assembly.formatted_history) == 8
        live = live_message(FOLLOW_UP_QUESTION, assembly.dynamic_user_context)
        prepared, _ = await served(monkeypatch, chat.built, live, security=True)
        return prepared.messages

    with monkeypatch.context() as before:
        without_the_loan(before)
        assert len(await sent()) == 2 + 1 + 8, "all of it was sent before the loan"
    assert len(await sent()) == 2 + 1 + 8
    before_the_loan, lent = filled["offered"]
    assert lent > before_the_loan, "recall must borrow some of it"


async def test_documents_keep_the_slack_recall_does_not_need(chat, monkeypatch):  # noqa: F811
    """Recall borrows the history slice it does not use, not RAG's slack (#4802 review)."""
    known_window(chat, monkeypatch)
    stored_history(chat, monkeypatch).extend(short_rows(8))
    chat.constitution = words(chat, 0.35)
    filled = fill_recall(chat, monkeypatch)
    filled["share"] = 1.0

    async def documents(_budget, *_args, **_options):
        return build_rag_section(" a" * 1_200, chat.manager.counter.count)

    monkeypatch.setattr(chat.manager, "_produce_rag", documents)
    with monkeypatch.context() as before:
        without_the_loan(before)
        await chat.plan(FOLLOW_UP_QUESTION)
        assert chat.built.sections["rag"].included, "the documents fit before the loan"
    await chat.plan(FOLLOW_UP_QUESTION)

    assert chat.built.sections["rag"].included, chat.built.assembly.warnings
    assert filled["offered"][-1] == create_budget(chat.manager.model, 8, elastic=True).memories


@pytest.mark.parametrize("recall_share", [0.0, 0.5], ids=["empty", "partial"])
async def test_unused_recall_loan_goes_back_to_history_before_rag(chat, monkeypatch, recall_share):  # noqa: F811
    known_window(chat, monkeypatch)
    rows = short_rows(8)
    chat.constitution = words(chat, 0.5)
    filled = fill_recall(chat, monkeypatch)
    filled["share"] = recall_share
    offered_to_rag = []

    async def documents(_query, *, max_tokens, **_options):
        offered_to_rag.append(max_tokens)
        # Legacy retrieval can return more than its slice. The elastic gate
        # decides whether the whole block fits.
        return " a" * (max_tokens + 100)

    monkeypatch.setattr(chat.manager.context_builder, "retrieve_context", documents)

    async def plan():
        return await chat.manager.build_context_plan(
            query=FOLLOW_UP_QUESTION, constitution=chat.constitution,
            conversation_history=rows, session_id=chat.session_id)

    with monkeypatch.context() as before:
        without_the_loan(before)
        baseline = await plan()
    assert baseline.sections["rag"].status is SectionStatus.EXCLUDED
    assert offered_to_rag[0] < create_budget(chat.manager.model, 8, elastic=True).rag
    lent = await plan()

    assert filled["offered"][-1] > 200, "recall should have enough unused loan to fit the block"
    assert offered_to_rag[1] == offered_to_rag[0]
    assert lent.sections["rag"].status is SectionStatus.EXCLUDED, "RAG spent the unused recall loan"
    memory = lent.budget_summary["allocations"]["memories"]
    assert memory["budget"] == memory["used"], "only the spent part of the loan stays with recall"
    assert lent.history_plan == baseline.history_plan


@pytest.mark.parametrize("reason", ["no-share-deficit", "anchor-cuts-history"])
async def test_no_loan_skips_full_history_formatting(chat, monkeypatch, reason):  # noqa: F811
    known_window(chat, monkeypatch)
    rows = stored_history(chat, monkeypatch)
    rows.extend(short_rows(8))
    if reason == "anchor-cuts-history":
        chat.constitution = words(chat, 0.5)
        for row in rows:
            row["content"] += words(chat, 0.1)
    fill_recall(chat, monkeypatch)
    builder = chat.manager.context_builder
    format_history = builder.format_conversation_history
    full_formats = []

    def track_full_formats(history, **options):
        if len(history) == len(rows) and options.get("max_tokens") is None:
            full_formats.append(len(history))
        return format_history(history, **options)

    monkeypatch.setattr(builder, "format_conversation_history", track_full_formats)
    assembly = await chat.plan(FOLLOW_UP_QUESTION)

    assert (len(assembly.formatted_history) < len(rows)) is (reason == "anchor-cuts-history")
    assert not full_formats, f"unneeded whole-history formatting when {reason}"


FOLLOW_UP_QUESTION = "Please describe the synthetic logistics plan in detail."


async def test_a_window_the_plan_can_only_estimate_lends_recall_nothing(chat, monkeypatch):  # noqa: F811
    """The plan does not fit the history then: the serving attempt does, for its own window."""
    await state_the_fact_elsewhere(chat)
    await add_messages(chat, [f"Synthetic filler item {n}." for n in range(8)])
    chat.constitution = words(chat, 0.5)
    offered = offered_to_recall(chat, monkeypatch)
    attempt = SimpleNamespace(
        vendor="synthetic", model="synthetic-unknown", budget_model="auto", provisional_model=True)

    await chat.plan(asks_for("amber"), model_attempt=attempt)

    assert offered == [chat.built.budget_summary["allocations"]["memories"]["budget"]]
    assert chat.built.history_plan is None
    with monkeypatch.context() as before:
        without_the_loan(before)
        await chat.plan(asks_for("amber"), model_attempt=attempt)
    assert offered[-1] == offered[0]
