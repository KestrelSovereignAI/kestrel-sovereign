import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "kestrel_sovereign"
    / "agent"
    / "operator_signals.py"
)
_SPEC = importlib.util.spec_from_file_location("operator_signals_under_test", _MODULE_PATH)
operator_signals = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(operator_signals)

OperatorSignalProducer = operator_signals.OperatorSignalProducer
SOURCE_AUTO_MODE = operator_signals.SOURCE_AUTO_MODE
SOURCE_GOVERNANCE_DELTA = operator_signals.SOURCE_GOVERNANCE_DELTA
SOURCE_TOKEN_BUDGET = operator_signals.SOURCE_TOKEN_BUDGET
supports_inline_system_for_next_route = (
    operator_signals.supports_inline_system_for_next_route
)


class _InlineModelAdapter:
    @staticmethod
    def _model_supports_inline_system(model):
        normalized = (model or "").lower().replace("_", "-")
        return "claude-opus-4-8" in normalized


class _LLM:
    def __init__(self, provider):
        self._provider = provider

    def resolve_provider_routing(self, *, model_override=None, force_local_only=False):
        return [self._provider], model_override


@pytest.mark.asyncio
async def test_auto_mode_uses_inline_system_when_route_and_model_support_it():
    agent = SimpleNamespace(did="agent-1")
    producer = OperatorSignalProducer(agent)
    producer.enqueue_auto_mode("session")
    llm = _LLM(
        {
            "name": "anthropic:api",
            "model": "claude-opus-4-8-20260601",
            "adapter": _InlineModelAdapter(),
            "capabilities": {"supports_inline_system": True},
        }
    )

    batch = await producer.collect_for_turn(
        session_id="s1",
        llm_service=llm,
        model_override=None,
        force_local_only=False,
        budget_summary=None,
        state_of_mind=None,
    )

    assert batch.role == "system"
    assert batch.keep_trailing_system is True
    assert batch.fallback is False
    assert [event.source for event in batch.events] == [SOURCE_AUTO_MODE]
    assert "auto-mode is now enabled" in batch.content


@pytest.mark.asyncio
async def test_auto_mode_falls_back_to_visible_user_notice_on_unsupported_route():
    agent = SimpleNamespace(did="agent-1")
    producer = OperatorSignalProducer(agent)
    producer.enqueue_auto_mode("off")
    llm = _LLM(
        {
            "name": "openai:api",
            "model": "gpt-5",
            "adapter": object(),
            "capabilities": {},
        }
    )

    batch = await producer.collect_for_turn(
        session_id="s1",
        llm_service=llm,
        model_override=None,
        force_local_only=False,
        budget_summary=None,
        state_of_mind=None,
    )

    assert batch.role == "user"
    assert batch.keep_trailing_system is False
    assert batch.fallback is True
    assert batch.content.startswith("<operator_notice>")
    assert "auto-mode is now disabled" in batch.content


@pytest.mark.asyncio
async def test_attempt_budget_notice_uses_final_size_and_commits_on_acceptance():
    producer = OperatorSignalProducer(SimpleNamespace(did="agent-1"))

    async def collect(used):
        def measure(_role, content, trim):
            if trim:
                assert "remaining token budget" not in content
            return used + (50 if "remaining token budget" in content else 0)

        return await producer.collect_for_turn(
            session_id="s1", llm_service=None, model_override=None, force_local_only=False,
            budget_summary={"total_budget": 10000, "total_used": 10000},
            state_of_mind=None, route_delivery=(True, "test/model"), measure_attempt=measure,
        )

    assert not (await collect(9951)).has_events
    refused = await collect(8500)
    assert [event.payload["remaining_tokens"] for event in refused.events] == [1450]
    await refused.settle_failed("no provider output")
    accepted = await collect(8500)
    assert accepted.events[0].payload["remaining_tokens"] == 1450
    await accepted.settle_delivered()
    accepted.commit_attempt_budget()
    assert not (await collect(8500)).has_events

    recovered = await collect(7000)
    assert not recovered.has_events
    assert not (await collect(8500)).has_events
    recovered.commit_attempt_budget()
    assert (await collect(8500)).events[0].source == SOURCE_TOKEN_BUDGET


@pytest.mark.asyncio
async def test_budget_notice_emits_only_when_crossing_low_threshold():
    producer = OperatorSignalProducer(SimpleNamespace(did="agent-1"))
    llm = _LLM({"name": "openai:api", "model": "gpt-5", "capabilities": {}})
    high = {"total_budget": 10000, "total_used": 7000}
    low = {"total_budget": 10000, "total_used": 8500}

    first = await producer.collect_for_turn(
        session_id="s1",
        llm_service=llm,
        model_override=None,
        force_local_only=False,
        budget_summary=high,
        state_of_mind=None,
    )
    second = await producer.collect_for_turn(
        session_id="s1",
        llm_service=llm,
        model_override=None,
        force_local_only=False,
        budget_summary=low,
        state_of_mind=None,
    )
    third = await producer.collect_for_turn(
        session_id="s1",
        llm_service=llm,
        model_override=None,
        force_local_only=False,
        budget_summary=low,
        state_of_mind=None,
    )

    assert not first.has_events
    assert [event.source for event in second.events] == [SOURCE_TOKEN_BUDGET]
    assert "remaining token budget" in second.content
    assert not third.has_events


@pytest.mark.asyncio
async def test_budget_notice_counts_external_provider_payload_reservation():
    """Tool schemas consume the same turn ceiling as named context sections."""

    producer = OperatorSignalProducer(SimpleNamespace(did="agent-1"))
    llm = _LLM({"name": "openai:api", "model": "gpt-5", "capabilities": {}})

    batch = await producer.collect_for_turn(
        session_id="s1",
        llm_service=llm,
        model_override=None,
        force_local_only=False,
        budget_summary={
            "total_budget": 7168,
            "total_used": 100,
            "external_reserved_tokens": 6120,
        },
        state_of_mind=None,
    )

    assert [event.source for event in batch.events] == [SOURCE_TOKEN_BUDGET]
    assert batch.events[0].payload["remaining_tokens"] == 948
    assert "948 tokens out of 7168" in batch.content


@pytest.mark.asyncio
async def test_governance_delta_emits_initial_state_and_dedupes_unchanged_state():
    producer = OperatorSignalProducer(SimpleNamespace(did="agent-1"))
    llm = _LLM({"name": "openai:api", "model": "gpt-5", "capabilities": {}})
    state = SimpleNamespace(
        provider="anthropic",
        model="claude-opus-4-8-20260601",
        governance_mode="complementary",
        transparency="published",
        delegated_principles=["honesty"],
        active_conflicts=[],
    )

    first = await producer.collect_for_turn(
        session_id="s1",
        llm_service=llm,
        model_override=None,
        force_local_only=False,
        budget_summary=None,
        state_of_mind=state,
    )
    second = await producer.collect_for_turn(
        session_id="s1",
        llm_service=llm,
        model_override=None,
        force_local_only=False,
        budget_summary=None,
        state_of_mind=state,
    )

    assert [event.source for event in first.events] == [SOURCE_GOVERNANCE_DELTA]
    assert "constitutional governance state has changed" in first.content
    assert not second.has_events


def test_supports_inline_system_requires_route_and_model_capability():
    llm = _LLM(
        {
            "name": "anthropic:api",
            "model": "claude-sonnet-4-5-20250929",
            "adapter": _InlineModelAdapter(),
            "capabilities": {"supports_inline_system": True},
        }
    )

    supported, route = supports_inline_system_for_next_route(
        llm, model_override=None, force_local_only=False
    )

    assert supported is False
    assert route == "anthropic:api/claude-sonnet-4-5-20250929"


def test_replay_strips_legacy_governance_without_losing_other_operator_events():
    from kestrel_sovereign.agent.operator_signals import (
        SOURCE_AUTO_MODE,
        SOURCE_GOVERNANCE_DELTA,
        _fallback_user_notice,
        _format_governance_notice,
        strip_replayed_governance_notices,
    )

    governance = _format_governance_notice({"model": "previous-model"})
    auto = "Earlier Auto Mode change"
    combined = _fallback_user_notice(f"{auto}\n\n{governance}")
    human = {"role": "user", "content": governance}
    earlier = {
        "id": "notice",
        "role": "user",
        "content": combined,
        "rendered_content": combined,
        "metadata": {
            "operator_signal": True,
            "sent_form": True,
            "operator_signal_sources": [SOURCE_AUTO_MODE, SOURCE_GOVERNANCE_DELTA],
        },
    }
    governance_only = {
        **earlier,
        "metadata": {
            **earlier["metadata"], "operator_signal_sources": [SOURCE_GOVERNANCE_DELTA],
        },
    }

    replayed, unchanged = strip_replayed_governance_notices([earlier, governance_only, human])
    assert replayed["content"] == replayed["rendered_content"] == _fallback_user_notice(auto)
    assert replayed["metadata"]["operator_signal_sources"] == [SOURCE_AUTO_MODE]
    assert earlier["rendered_content"] == combined
    assert unchanged is human
