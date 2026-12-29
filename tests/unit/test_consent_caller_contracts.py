"""Contract tests for consent integration at feature call sites."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from kestrel_sdk.tools.result import ToolResultStatus
from kestrel_sovereign.agent.constitution import ConstitutionMixin
from kestrel_sovereign.features.consent import ConsentFeature
from kestrel_sovereign.features.model.feature import ModelAgent
from kestrel_sovereign.privacy import PRIVACY_PRESETS, PrivacyConfig, PrivacyMode


def _make_consent():
    consent = MagicMock()
    consent.request_consent = AsyncMock(return_value=None)
    return consent


@pytest.fixture
async def privacy_reflection(native_tool_effect_agent, monkeypatch):
    """Real transitions, consent protocol and SQLite. Deny generation before any provider."""
    agent = await native_tool_effect_agent(did="did:test:privacy-reflection")
    consent = ConsentFeature(agent)
    await consent.initialize()
    agent.features = {"ConsentFeature": consent}
    requests, generation = [], []
    request = consent.request_consent

    async def observe(action_type, details):
        requests.append((action_type, details))
        return await request(action_type, details)

    async def deny_generation(**_kwargs):
        generation.append(
            (agent.privacy_mode, agent.storage.privacy_mode, agent.privacy_agent.privacy_mode)
        )
        raise ConnectionRefusedError("offline test")

    monkeypatch.setattr(consent, "request_consent", observe)
    monkeypatch.setattr(agent.llm_service, "generate", deny_generation)
    yield agent, requests, generation
    assert (await consent.consent_stats()).data["total"] == 0


class TestPrivacyConsentCaller:
    async def test_eligible_reflection_precedes_transition_and_never_vetoes(self, privacy_reflection):
        agent, requests, generation = privacy_reflection
        for target in (PrivacyMode.PUBLIC, PrivacyMode.NORMAL):
            origin = agent.privacy_mode
            assert (await agent.set_privacy_mode_with_effects(target)).applied
            assert requests.pop() == ("privacy_mode_change", {"from": origin.value, "to": target.value})
            assert generation.pop() == (origin, origin, origin)
            assert agent.privacy_mode is agent.storage.privacy_mode is target
            assert agent.privacy_agent.privacy_mode is target
        assert requests == generation == []

    @pytest.mark.parametrize("mode", [
        PrivacyMode.ISOLATED, PrivacyMode.EPHEMERAL, PrivacyMode.ANONYMOUS, PrivacyMode.DEIDENTIFIED,
    ])
    async def test_restricted_entry_and_exit_do_not_reflect(self, privacy_reflection, mode):
        agent, requests, generation = privacy_reflection
        for target in (mode, PrivacyMode.NORMAL):
            assert (await agent.set_privacy_mode_with_effects(target)).applied
            assert agent.privacy_mode is agent.storage.privacy_mode is target
            assert agent.privacy_agent.privacy_mode is target
            assert requests == generation == []

    async def test_restricted_to_restricted_and_retry_remain_silent(self, privacy_reflection):
        agent, requests, generation = privacy_reflection
        for target in (PrivacyMode.ISOLATED, PrivacyMode.ISOLATED, PrivacyMode.ANONYMOUS, PrivacyMode.NORMAL):
            assert (await agent.set_privacy_mode_with_effects(target)).applied
        assert requests == generation == []

    @pytest.mark.parametrize("restriction", [{"processing": "local"}, {"storage": "pii_redacted"}])
    async def test_processing_and_storage_must_each_allow_reflection(
        self, privacy_reflection, monkeypatch, restriction
    ):
        agent, requests, generation = privacy_reflection
        # Tighten one dimension at a time so neither guard can mask the other.
        monkeypatch.setitem(PRIVACY_PRESETS, "public", PrivacyConfig(sharing="public", **restriction))
        for target in (PrivacyMode.PUBLIC, PrivacyMode.NORMAL):
            assert (await agent.set_privacy_mode_with_effects(target)).applied
            assert requests == generation == []

    async def test_destructive_confirmation_and_cancel_preserve_privacy(self, privacy_reflection):
        agent, requests, generation = privacy_reflection
        assert (await agent.set_privacy_mode_with_effects(PrivacyMode.PUBLIC)).applied
        requests.clear()
        generation.clear()
        for confirm in (False, True):
            staged = await agent.set_privacy_mode_with_effects(PrivacyMode.EPHEMERAL)
            assert staged.requires_confirmation and agent.privacy_mode is PrivacyMode.PUBLIC
            if confirm:
                assert (await agent.confirm_privacy_transition()).applied
                assert agent.privacy_mode is PrivacyMode.EPHEMERAL
            else:
                await agent.cancel_privacy_transition()
                assert agent.privacy_mode is PrivacyMode.PUBLIC
            assert requests == generation == []
        assert (await agent.set_privacy_mode_with_effects(PrivacyMode.NORMAL)).applied
        assert requests == generation == []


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
