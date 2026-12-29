"""Memory reconciliation must not spend the clipped exchange's serving reserve."""

import uuid
from dataclasses import replace

from kestrel_sovereign.agent.context_manager import CONTEXT_HISTORY_LIMIT
from kestrel_sovereign.agent.context_stages import (
    ClippedQuestion, PinnedSummary, assemble_dynamic_user_context, wrap_memories,
)
from kestrel_sovereign.agent.pinned_summary import PINNED_SUMMARY_KEY
from kestrel_sovereign.agent.streaming import TurnPrompt
from kestrel_sovereign.agent.token_budget import RESPONSE_RESERVE
from kestrel_sovereign.agent.token_counter import _discovered_context_limits
from kestrel_sovereign.llm.streaming import PromptAttempt
from kestrel_sovereign.security.input_guardrails import append_security_addendum
from tests.unit.test_continuity_sent_form_follow_ups import asks_for
from tests.unit.test_latest_exchange_addendum import _ServingAgent
from tests.unit.test_pinned_summary_clip import note
from tests.unit.test_pinned_summary_slot import (  # noqa: F401 (fixture)
    FACT, add_summary, assert_sendable, chat, large_exchange, live_message, served, words,
)
from tests.unit.test_replay_without_retrieved_context import long_summary


async def test_durable_second_recall_respects_the_served_exchange(chat, monkeypatch):  # noqa: F811
    monkeypatch.setenv("KESTREL_CONTEXT_C_DURABLE_SALVAGE", "true")
    pin = await add_summary(chat, long_summary() * 5)
    # The reply outranks the four short notes. The longer note takes
    # its place only when history already includes the whole reply.
    for n in range(5):
        await chat.privacy_agent.add_conversation(
            "assistant", note(n) + (" 2" * 70 if n == 4 else ""),
            metadata={"importance": 0.35 if n == 4 else 0.8}, session_id=str(uuid.uuid4()))
    question, answer = large_exchange(chat, 0.62, 0.54)
    await chat.privacy_agent.add_conversation(
        **question, metadata={PINNED_SUMMARY_KEY: pin}, session_id=chat.session_id)
    await chat.privacy_agent.add_conversation(
        "assistant", FACT + answer["content"], metadata={"importance": 0.99},
        session_id=chat.session_id)
    rows = await chat.privacy_agent.get_conversation_history(
        limit=CONTEXT_HISTORY_LIMIT, session_id=chat.session_id)
    reply_id = rows[-1]["id"]
    chat.constitution = words(chat, 0.3)
    retrieve = chat.manager.memory_manager.retrieve_memories
    calls = []

    async def observed(**kwargs):
        block = await retrieve(**kwargs)
        calls.append((kwargs, block))
        return block

    monkeypatch.setattr(chat.manager.memory_manager, "retrieve_memories", observed)
    query = asks_for("amber")
    prefix = "Synthetic extension instructions.\n"
    trial = await chat.plan(query, extension_prefix=prefix)
    counter = chat.manager.counter
    budget = chat.built.total_budget
    system = {"role": "system", "content": prefix + append_security_addendum(trial.system_prompt)}
    slot, clip, reply = trial.messages
    assert isinstance(slot, PinnedSummary) and slot.row_id == pin
    assert isinstance(clip, ClippedQuestion) and clip.question_ends.row_id == rows[0]["id"]
    assert reply.row_id == reply_id

    # With a short query both lookups really run and the replacement fits.
    (_, first), (_, expanded) = calls
    assert reply_id in first.message_ids and note(4) not in first.text
    assert reply_id not in expanded.message_ids and note(4) in expanded.text
    assert counter.count(expanded.text) > counter.count(first.text)
    marker = {"role": "user", "content": replace(clip.question_ends, head="", tail="").render()}
    context = assemble_dynamic_user_context([wrap_memories(first.text)])

    # Keep the same search terms, but fill the first block's remaining
    # payload exactly. The mark cannot shrink any further at serving.
    fixed = [system, slot, marker, reply]
    room = budget - counter.count_rendered_messages([*fixed, live_message(query, context)])
    assert room > 0
    query += " ?" * room
    assert counter.count_rendered_messages([*fixed, live_message(query, context)]) == budget

    calls.clear()
    plan = await chat.plan(query, extension_prefix=prefix)
    live = await chat.manager.build_context(
        query=query, constitution=chat.constitution, include_rag=False, prepare_attempts=True,
        conversation_history=rows, session_id=chat.session_id, extension_prefix=prefix)
    assert plan.messages == live.messages == [slot, marker, reply]
    assert plan.dynamic_user_context == live.dynamic_user_context
    assert len(calls) == 4
    for (_, shown), (corrected, second) in (calls[:2], calls[2:]):
        assert shown.message_ids == first.message_ids
        assert corrected["exclude_ids"] == {pin, reply_id}
        assert reply_id not in second.message_ids

    attempt = PromptAttempt("synthetic:api", "synthetic", "scripted")
    monkeypatch.setitem(_discovered_context_limits, attempt.budget_model, budget + RESPONSE_RESERVE)
    agent = _ServingAgent()
    agent.context_manager = chat.manager
    prompt = TurnPrompt.for_context(agent, live, prefix, chat.session_id)
    wire = live_message(query, live.dynamic_user_context)
    bare = {"role": "system", "content": prefix + live.system_prompt}
    prepared = await prompt.prepare(
        attempt, {"name": attempt.route, "adapter": object()}, [bare, *live.messages, wire], None)
    await prepared.accept()
    assert_sendable(prepared.messages)
    assert prepared.messages == [system, slot, marker, reply, wire]
    assert counter.count_rendered_messages(prepared.messages) <= budget
    assert note(4) not in live.dynamic_user_context
    assert all(note(i) in live.dynamic_user_context for i in range(4))
    assert all(calls[i][0]["max_tokens"] == counter.count(first.text) for i in (1, 3))
    retained = await chat.privacy_agent.get_conversation_history(
        limit=CONTEXT_HISTORY_LIMIT, session_id=chat.session_id)
    assert [(r["id"], r["content"]) for r in retained] == [(r["id"], r["content"]) for r in rows]


async def test_an_older_pin_dependent_reply_does_not_block_corrected_recall(chat, monkeypatch):
    monkeypatch.delenv("KESTREL_CONTEXT_C_DURABLE_SALVAGE", raising=False)
    pin = await add_summary(chat, "Summary of a separate synthetic conversation.")
    older_question = await chat.privacy_agent.add_conversation(
        "user", FACT + " " + words(chat, 0.68),
        metadata={PINNED_SUMMARY_KEY: pin}, session_id=chat.session_id,
    )
    older_reply = await chat.privacy_agent.add_conversation(
        "assistant", "Older reply. " + words(chat, 0.10), session_id=chat.session_id,
    )
    latest_question = await chat.privacy_agent.add_conversation(
        "user", "Newest question.", session_id=chat.session_id,
    )
    latest_reply = await chat.privacy_agent.add_conversation(
        "assistant", "Newest reply.", session_id=chat.session_id,
    )
    await chat.privacy_agent.add_conversation(
        "assistant", note(0) + " 2" * 65, metadata={"importance": 0.35},
        session_id=str(uuid.uuid4()),
    )
    chat.constitution = words(chat, 0.30)
    # The first recall can overestimate which original rows replay holds.
    monkeypatch.setattr(chat.manager, "_estimate_sent_rows", lambda *a, **kw: {pin, older_question})
    retrieve = chat.manager.memory_manager.retrieve_memories
    calls = []

    async def observed(**kwargs):
        result = await retrieve(**kwargs)
        calls.append((kwargs, result))
        return result

    monkeypatch.setattr(chat.manager.memory_manager, "retrieve_memories", observed)
    query = asks_for("amber")
    short = await chat.plan(query)
    assert short.pinned_summary.row_id == pin
    assert [row.row_id for row in short.formatted_history] == [
        older_reply, latest_question, latest_reply,
    ]
    assert short.formatted_history[0].question_cut
    assert FACT in short.dynamic_user_context, "the corrected lookup can recover the older question"
    assert not chat.built.durable_salvage_enabled

    # Overfill the actual wire budget with the live query. Serving can give up
    # the older reply, but the planner has not fitted a replacement for the
    # latest pair and therefore has no measured latest-pair reserve to protect.
    counter = chat.manager.counter
    prefix = [{"role": "system", "content": short.system_prompt}, *short.messages]
    budget = chat.built.total_budget
    spare = budget - counter.count_rendered_messages([*prefix, live_message(query)])
    assert spare > 0
    query += " ?" * (spare + 8)
    assert counter.count_rendered_messages([*prefix, live_message(query)]) > budget

    calls.clear()
    assembly = await chat.plan(query)
    assert [row.row_id for row in assembly.formatted_history] == [
        older_reply, latest_question, latest_reply,
    ]
    assert assembly.formatted_history[0].question_cut
    assert len(calls) == 2
    assert older_question in calls[0][0]["exclude_ids"]
    assert older_question not in calls[1][0]["exclude_ids"]
    correction = calls[1][1]
    assert correction is not None and older_question in correction.message_ids
    assert FACT in assembly.dynamic_user_context, "the older reply's marker blocked corrected recall"

    prepared, _ = await served(monkeypatch, chat.built, live_message(query, assembly.dynamic_user_context))
    assert_sendable(prepared.messages)
    assert FACT in prepared.messages[-1]["content"]
