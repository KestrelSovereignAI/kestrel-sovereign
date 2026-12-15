"""Contract tests for consent integration at feature call sites."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from kestrel_sdk.tools.result import ToolResultStatus
from kestrel_sovereign.agent.constitution import ConstitutionMixin
from kestrel_sovereign.features.model.feature import ModelAgent
from kestrel_sovereign.privacy import PrivacyMode
from kestrel_sovereign.features.privacy.feature import PrivacyTransitionDecision


def _make_consent():
    consent = MagicMock()
    consent.request_consent = AsyncMock(return_value=None)
    return consent


def _no_confirm_evaluate():
    # Mock evaluate_transition for non-destructive transitions (never
    # PUBLIC→EPHEMERAL), so the agent applies rather than staging pending.
    return MagicMock(side_effect=lambda m: PrivacyTransitionDecision(target=m, requires_confirmation=False))


class TestPrivacyConsentCaller:
    @pytest.mark.asyncio
    async def test_set_privacy_mode_requests_consent_before_transition(self, native_tool_effect_agent, monkeypatch):
        agent = await native_tool_effect_agent(did="did:test:123")
        monkeypatch.setattr(agent.storage, "set_privacy_mode",
            MagicMock(wraps=agent.storage.set_privacy_mode))
        monkeypatch.setattr(agent.privacy_agent, "set_mode",
            MagicMock(wraps=agent.privacy_agent.set_mode))
        consent = _make_consent()
        agent.features = {"ConsentFeature": consent}

        await agent.set_privacy_mode(PrivacyMode.EPHEMERAL)

        consent.request_consent.assert_awaited_once_with(
            "privacy_mode_change",
            {"from": "normal", "to": "ephemeral"},
        )
        agent.storage.set_privacy_mode.assert_called_once_with(PrivacyMode.EPHEMERAL)
        agent.privacy_agent.set_mode.assert_called_once_with(PrivacyMode.EPHEMERAL)
        assert agent.privacy_mode is PrivacyMode.EPHEMERAL
        assert agent.storage.privacy_mode is PrivacyMode.EPHEMERAL
        assert agent.privacy_agent.privacy_mode is PrivacyMode.EPHEMERAL


def _make_ctx_builder_stub():
    """Context-builder stub for set_model() pre-switch safety check.

    The real code calls ``estimate_effective_history_tokens`` to decide whether
    switching to the target model would overflow its history budget. Return a
    generous budget so the switch is considered safe.
    """
    ctx = MagicMock()
    ctx.estimate_effective_history_tokens = MagicMock(return_value={
        "effective_tokens": 0,
        "raw_tokens": 0,
        "history_budget": 100000,
        "context_limit": 200000,
        "messages_kept": 0,
    })
    return ctx


class TestModelConsentCaller:
    @pytest.mark.asyncio
    async def test_model_change_requests_consent_before_switch(self):
        parent_agent = MagicMock()
        parent_agent.storage = MagicMock()
        parent_agent.storage.get_conversation_history = AsyncMock(return_value=[])
        parent_agent.context_builder = _make_ctx_builder_stub()
        parent_agent.features = {"ConsentFeature": _make_consent()}

        model_agent = ModelAgent(agent=parent_agent)
        model_agent.llm_service = MagicMock()
        model_agent.llm_service.prepare_plan_pin = AsyncMock()
        model_agent.llm_service.get_model_preference = MagicMock(
            return_value={"vendor": "openai", "model": "gpt-5", "route": None}
        )
        model_agent.llm_service.set_model_preference = MagicMock()
        # Bypass OpenRouter cache lookup — this test proves consent plumbing,
        # not model catalog resolution.
        model_agent._is_openrouter_model = AsyncMock(return_value=False)

        result = await model_agent.set_model("openai/gpt-5-mini")

        assert result.status is ToolResultStatus.OK
        assert result.data["success"] is True
        parent_agent.features["ConsentFeature"].request_consent.assert_awaited_once_with(
            "model_change",
            {"from": "gpt-5", "to": "gpt-5-mini", "vendor": "openai", "route": None},
        )
        model_agent.llm_service.set_model_preference.assert_called_once_with(
            "gpt-5-mini", "openai", None
        )

    @pytest.mark.asyncio
    async def test_model_change_proceeds_when_consent_fails(self):
        parent_agent = MagicMock()
        parent_agent.storage = MagicMock()
        parent_agent.storage.get_conversation_history = AsyncMock(return_value=[])
        parent_agent.context_builder = _make_ctx_builder_stub()
        consent = _make_consent()
        consent.request_consent = AsyncMock(side_effect=RuntimeError("consent unavailable"))
        parent_agent.features = {"ConsentFeature": consent}

        model_agent = ModelAgent(agent=parent_agent)
        model_agent.llm_service = MagicMock()
        model_agent.llm_service.prepare_plan_pin = AsyncMock()
        model_agent.llm_service.get_model_preference = MagicMock(
            return_value={"vendor": "openai", "model": "gpt-5", "route": None}
        )
        model_agent.llm_service.set_model_preference = MagicMock()
        model_agent._is_openrouter_model = AsyncMock(return_value=False)

        result = await model_agent.set_model("openai/gpt-5-mini")

        assert result.status is ToolResultStatus.OK
        assert result.data["success"] is True
        model_agent.llm_service.set_model_preference.assert_called_once_with(
            "gpt-5-mini", "openai", None
        )


class _ConstitutionHarness(ConstitutionMixin):
    def _get_timestamp(self):
        return "2026-03-19T12:00:00Z"


class TestSafeModeConsentCaller:
    @pytest.mark.asyncio
    async def test_enter_safe_mode_records_consent_and_system_event(self):
        harness = _ConstitutionHarness()
        harness.features = {"ConsentFeature": _make_consent()}
        harness.privacy_agent = MagicMock()
        harness.privacy_agent.add_conversation = AsyncMock()
        harness._safe_mode = False

        await harness.enter_safe_mode("integrity failure")

        harness.features["ConsentFeature"].request_consent.assert_awaited_once_with(
            "safe_mode_entry",
            {"reason": "integrity failure"},
        )
        assert harness._safe_mode is True
        harness.privacy_agent.add_conversation.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_enter_safe_mode_proceeds_when_consent_fails(self):
        consent = _make_consent()
        consent.request_consent = AsyncMock(side_effect=RuntimeError("consent unavailable"))

        harness = _ConstitutionHarness()
        harness.features = {"ConsentFeature": consent}
        harness.privacy_agent = MagicMock()
        harness.privacy_agent.add_conversation = AsyncMock()
        harness._safe_mode = False

        await harness.enter_safe_mode("integrity failure")

        assert harness._safe_mode is True
        harness.privacy_agent.add_conversation.assert_awaited_once()
