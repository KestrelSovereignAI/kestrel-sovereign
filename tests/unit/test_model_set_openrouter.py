"""
Unit tests for model-set command with OpenRouter models.

OpenRouter models have format "provider/model" (e.g., "google/gemini-3-pro-preview")
but the actual provider should be "openrouter", not "google".
"""
import json
import logging
from types import SimpleNamespace

import pytest
from unittest.mock import MagicMock

from kestrel_sdk.tools.result import ToolResultStatus
from kestrel_sovereign.features.model.feature import ModelAgent
from kestrel_sovereign.logging_config import content_log_summary
from kestrel_sovereign.llm.model_cache import get_shared_model_cache
from kestrel_sovereign.llm.model_metadata import ModelInfo


class TestModelSetOpenRouter:
    """Test that model-set correctly identifies OpenRouter models."""

    @pytest.fixture(autouse=True)
    def clear_shared_model_cache(self):
        cache = get_shared_model_cache()
        cache.clear()
        yield
        cache.clear()

    async def _feature(self) -> tuple[ModelAgent, MagicMock]:
        llm_service = MagicMock()
        llm_service.get_model_preference.return_value = {"model": "auto"}
        agent = SimpleNamespace(llm_service=llm_service, features={})
        feature = ModelAgent(agent)
        await feature.initialize()
        return feature, llm_service

    def _model_changed_payload(self, message: str) -> dict:
        marker = "MODEL_CHANGED:"
        assert marker in message
        return json.loads(message.split(marker, 1)[1])

    @pytest.mark.asyncio
    async def test_cached_openrouter_model_keeps_full_id_and_uses_openrouter(self):
        """OpenRouter-hosted vendor/model IDs must not be split as direct vendors."""
        get_shared_model_cache().set([
            ModelInfo(
                id="google/gemini-3-pro-preview",
                provider="openrouter",
                display_name="Gemini 3 Pro Preview",
            ),
        ])
        feature, llm_service = await self._feature()

        result = await feature.set_model("google/gemini-3-pro-preview")

        assert result.status is ToolResultStatus.OK
        assert result.data["vendor"] == "openrouter"
        assert result.data["model_name"] == "google/gemini-3-pro-preview"
        assert result.data["model"] == "openrouter/google/gemini-3-pro-preview"
        llm_service.set_model_preference.assert_called_once_with(
            "google/gemini-3-pro-preview",
            "openrouter",
            None,
        )
        assert self._model_changed_payload(result.data["message"]) == {
            "model": "openrouter/google/gemini-3-pro-preview",
            "vendor": "openrouter",
            "route": None,
            "model_name": "google/gemini-3-pro-preview",
        }

    @pytest.mark.asyncio
    async def test_openrouter_only_vendor_fallback_uses_openrouter_without_cache(self):
        """Known OpenRouter-only prefixes still route through OpenRouter before discovery."""
        feature, llm_service = await self._feature()

        result = await feature.set_model("meta-llama/llama-3.3-70b-instruct")

        assert result.status is ToolResultStatus.OK
        assert result.data["vendor"] == "openrouter"
        assert result.data["model_name"] == "meta-llama/llama-3.3-70b-instruct"
        llm_service.set_model_preference.assert_called_once_with(
            "meta-llama/llama-3.3-70b-instruct",
            "openrouter",
            None,
        )

    @pytest.mark.asyncio
    async def test_direct_provider_model_is_split_into_provider_and_model(self):
        """Direct provider models keep the provider prefix as routing metadata."""
        feature, llm_service = await self._feature()

        result = await feature.set_model("openai/gpt-5")

        assert result.status is ToolResultStatus.OK
        assert result.data["vendor"] == "openai"
        assert result.data["model_name"] == "gpt-5"
        assert result.data["model"] == "openai/gpt-5"
        llm_service.set_model_preference.assert_called_once_with("gpt-5", "openai", None)

    @pytest.mark.asyncio
    async def test_bare_model_has_no_vendor(self):
        """Bare model IDs should not invent routing metadata."""
        feature, llm_service = await self._feature()

        result = await feature.set_model("gpt-5")

        assert result.status is ToolResultStatus.OK
        assert result.data["vendor"] is None
        assert result.data["model_name"] == "gpt-5"
        assert result.data["model"] == "gpt-5"
        llm_service.set_model_preference.assert_called_once_with("gpt-5", None, None)

    @pytest.mark.asyncio
    async def test_model_switch_failure_logs_frames_without_private_cause(self, caplog):
        feature, llm_service = await self._feature()
        cause_private_value = "private-model-history-" + "content"
        outer_private_value = "private-model-target-" + "value"

        def fail_resolution(*_args):
            try:
                raise ValueError(cause_private_value)
            except ValueError as cause:
                raise RuntimeError(
                    f"model resolution failed: {outer_private_value}"
                ) from cause

        llm_service.resolve_model_preference.side_effect = fail_resolution

        with caplog.at_level(logging.ERROR, logger="kestrel_sovereign.features.model.feature"):
            result = await feature.set_model("openai/gpt-5")

        assert result.status is ToolResultStatus.ERROR
        assert "fail_resolution" in caplog.text
        assert content_log_summary(repr(("openai", None, "gpt-5"))) in caplog.text
        assert cause_private_value not in caplog.text
        assert outer_private_value not in caplog.text

    @pytest.mark.asyncio
    async def test_two_argument_failure_logs_distinct_target_summaries(self, caplog):
        feature, llm_service = await self._feature()
        llm_service.resolve_model_preference.side_effect = RuntimeError(
            "model resolution failed"
        )

        with caplog.at_level(logging.ERROR, logger="kestrel_sovereign.features.model.feature"):
            await feature.set_model("openai", "gpt-5")
            await feature.set_model("openai", "gpt-5-mini")

        assert content_log_summary(repr(("openai", None, "gpt-5"))) in caplog.text
        assert content_log_summary(repr(("openai", None, "gpt-5-mini"))) in caplog.text
        assert "openai/gpt-5" not in caplog.text

    @pytest.mark.asyncio
    async def test_non_string_target_keeps_tool_failure_result(self, caplog):
        feature, llm_service = await self._feature()
        llm_service.resolve_model_preference.side_effect = ValueError(
            "invalid model target"
        )

        with caplog.at_level(logging.ERROR, logger="kestrel_sovereign.features.model.feature"):
            result = await feature.set_model(["gpt-5"])

        assert result.status is ToolResultStatus.ERROR
        assert content_log_summary(repr((None, None, ["gpt-5"]))) in caplog.text

    @pytest.mark.asyncio
    async def test_failure_log_distinguishes_openrouter_from_direct_provider(self, caplog):
        get_shared_model_cache().set([
            ModelInfo(
                id="openai/gpt-5",
                provider="openrouter",
                display_name="GPT-5 via OpenRouter",
            ),
        ])
        feature, llm_service = await self._feature()
        llm_service.resolve_model_preference.side_effect = RuntimeError(
            "model resolution failed"
        )

        with caplog.at_level(logging.ERROR, logger="kestrel_sovereign.features.model.feature"):
            await feature.set_model("openai/gpt-5")
            await feature.set_model("openai", "gpt-5")

        assert content_log_summary(
            repr(("openrouter", None, "openai/gpt-5"))
        ) in caplog.text
        assert content_log_summary(repr(("openai", None, "gpt-5"))) in caplog.text
