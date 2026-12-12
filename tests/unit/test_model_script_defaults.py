"""Contracts for model-selecting operational scripts."""

from unittest.mock import patch

import pytest

from scripts.bench_prompt_cache_providers import (
    ProviderResult,
    _print_report,
    anthropic_bench_options,
    resolve_anthropic_bench_model,
)
from scripts.verify_character_consistency import resolve_verification_model


def test_character_verification_script_uses_resolved_anthropic_default():
    with patch(
        "scripts.verify_character_consistency.resolve_provider_default",
        return_value="claude-sonnet-4-6-latest",
    ):
        assert resolve_verification_model() == "claude-sonnet-4-6-latest"


def test_character_verification_script_allows_explicit_override():
    with patch.dict(
        "os.environ",
        {"CHARACTER_VERIFY_MODEL": "claude-opus-override"},
        clear=False,
    ):
        assert resolve_verification_model() == "claude-opus-override"


def test_anthropic_cache_benchmark_defaults_to_sonnet_55(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_BENCH_MODEL", raising=False)

    model = resolve_anthropic_bench_model()

    assert model == "claude-sonnet-5-5"
    assert anthropic_bench_options(model) == {
        "thinking": {"type": "between_tools"},
        "output_config": {"effort": "low"},
    }


def test_anthropic_cache_benchmark_preserves_override(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BENCH_MODEL", "claude-sonnet-5")

    model = resolve_anthropic_bench_model()

    assert model == "claude-sonnet-5"
    assert anthropic_bench_options(model) == {}


@pytest.mark.parametrize("override", ["", " \t"])
def test_anthropic_cache_benchmark_rejects_blank_override(monkeypatch, override):
    monkeypatch.setenv("ANTHROPIC_BENCH_MODEL", override)

    with pytest.raises(ValueError, match="ANTHROPIC_BENCH_MODEL"):
        resolve_anthropic_bench_model()


@pytest.mark.parametrize(("status", "expected"), [("error", 1), ("skipped", 0)])
def test_cache_benchmark_reports_request_errors_as_failures(status, expected):
    assert _print_report([ProviderResult(name="anthropic", status=status)]) == expected
