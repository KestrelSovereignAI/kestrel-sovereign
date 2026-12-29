"""A transport-only clip must leave room for the complete system message."""

import pytest

from kestrel_sovereign.agent.context_manager import CONTEXT_HISTORY_LIMIT
from kestrel_sovereign.agent.context_stages import ClippedQuestion, PinnedSummary
from kestrel_sovereign.agent.pinned_summary import PINNED_SUMMARY_KEY
from kestrel_sovereign.agent.streaming import StreamingMixin, TurnPrompt
from kestrel_sovereign.agent.token_budget import RESPONSE_RESERVE
from kestrel_sovereign.agent.token_counter import _discovered_context_limits
from kestrel_sovereign.kestrel_agent import KestrelAgent
from kestrel_sovereign.llm.streaming import PromptAttempt
from kestrel_sovereign.security.input_guardrails import append_security_addendum
from tests.unit.test_pinned_summary_slot import (  # noqa: F401 (fixture)
    FACT, FOLLOW_UP, add_summary, assert_sendable, chat, fill_live_tokens,
    large_exchange, live_message, words,
)
from tests.unit.test_replay_without_retrieved_context import long_summary


class _ServingAgent:
    """Run the production post-build assembly without optional feature listings."""
    _cached_features_prompt = ""
    _assemble_post_build_system_prompt = KestrelAgent._assemble_post_build_system_prompt


@pytest.mark.parametrize("extra", ["security", "extension", "attachment"])
@pytest.mark.parametrize("pinned", [False, True])
async def test_durable_exchange_reserves_the_complete_serving_prompt(
    chat, monkeypatch, pinned, extra,  # noqa: F811
):
    monkeypatch.setenv("KESTREL_CONTEXT_C_DURABLE_SALVAGE", "true")
    pin = await add_summary(chat, FACT + long_summary() * 5) if pinned else None
    question, answer = large_exchange(chat, 0.4, 0.02)
    await chat.privacy_agent.add_conversation(
        **question, metadata={PINNED_SUMMARY_KEY: pin} if pinned else {},
        session_id=chat.session_id)
    await chat.privacy_agent.add_conversation(**answer, session_id=chat.session_id)
    original = await chat.stored_rows()
    rows = await chat.privacy_agent.get_conversation_history(
        limit=CONTEXT_HISTORY_LIMIT, session_id=chat.session_id)
    chat.constitution = words(chat, 0.6)
    trial = await chat.plan(FOLLOW_UP)
    counter = chat.manager.counter
    budget = chat.built.total_budget
    assert isinstance(trial.messages[-2], ClippedQuestion)
    assert (trial.pinned_summary is not None) is pinned
    # The last two cases leave room for security, but not the extension
    # or the lazy attachment notice. Each separately forces a smaller clip.
    prefix = "Synthetic extension instructions.\n" if extra == "extension" else ""
    suffix = StreamingMixin._lazy_attachment_hint(
        [{"hash": "sample", "name": "note.txt"}] if extra == "attachment" else [])
    protected = append_security_addendum(trial.system_prompt)
    edge = {"role": "system", "content": trial.system_prompt if extra == "security" else protected}
    fixed = counter.count_messages([edge, *trial.messages, {"role": "user", "content": ""}])
    query = fill_live_tokens(counter, budget - fixed)
    user = live_message(query)
    assert counter.count_messages([edge, *trial.messages, user]) == budget
    user["content"] += suffix
    cost = counter.count_messages([
        {"role": "system", "content": prefix + protected}, *trial.messages, user]) - budget
    assert counter.count(trial.messages[-2]["content"]) > cost > 0

    plan = await chat.plan(query, extension_prefix=prefix, live_suffix=suffix)
    live = await chat.manager.build_context(
        query=query, constitution=chat.constitution, include_rag=False, prepare_attempts=True,
        conversation_history=rows, session_id=chat.session_id, extension_prefix=prefix, live_suffix=suffix)
    assert not live.degraded_mode and not live.dynamic_user_context
    assert live.messages == plan.messages
    assert isinstance(live.messages[-2], ClippedQuestion)
    assert isinstance(live.messages[0], PinnedSummary) is pinned
    assert live.messages[-1].row_id == rows[-1]["id"]

    attempt = PromptAttempt("synthetic:api", "synthetic", "scripted")
    monkeypatch.setitem(_discovered_context_limits, attempt.budget_model, budget + RESPONSE_RESERVE)
    agent = _ServingAgent()
    agent.context_manager = chat.manager
    prompt = TurnPrompt.for_context(agent, live, prefix, chat.session_id)
    system = {"role": "system", "content": prefix + live.system_prompt}
    prepared = await prompt.prepare(
        attempt, {"name": attempt.route, "adapter": object()}, [system, *live.messages, user], None)
    await prepared.accept()
    assert_sendable(prepared.messages)
    assert prepared.system_prompt == prefix + protected
    assert prepared.messages[1:] == [*live.messages, user]
    assert counter.count_rendered_messages(prepared.messages) <= budget
    assert await chat.stored_rows() == original


    # A provider can disclose a smaller window after the durable plan was
    # committed. The marked question can shrink, but no row can be retired.
    smaller = counter.count_rendered_messages(prepared.messages) - 1
    monkeypatch.setitem(_discovered_context_limits, attempt.budget_model, smaller + RESPONSE_RESERVE)
    original_clip = live.messages[-2]["content"]
    second = await prompt.prepare(
        attempt, {"name": attempt.route, "adapter": object()}, [system, *live.messages, user], None)
    assert second.system_prompt == prefix + protected
    assert second.messages[1:-3] == live.messages[:-2]
    assert isinstance(second.messages[-3], ClippedQuestion)
    assert len(second.messages[-3]["content"]) < len(original_clip)
    assert second.messages[-2] is live.messages[-1]
    assert second.messages[-1] == user
    assert counter.count_rendered_messages(second.messages) <= smaller
    assert live.messages[-2]["content"] == original_clip
    assert await chat.stored_rows() == original
