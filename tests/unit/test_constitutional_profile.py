"""
Unit tests for Constitutional Profile Service.
"""
import pytest

from kestrel_sovereign.llm.constitutional_profile import (
    ConstitutionalProfileService,
    ConstitutionalProfile,
    StateOfMind,
    PromptAdaptation,
    get_profile_service
)


@pytest.fixture
def profile_service():
    """Create a profile service instance for testing."""
    # Use the default config path
    service = ConstitutionalProfileService()
    service.load()
    return service


def test_load_profiles(profile_service):
    """Test that profiles are loaded successfully."""
    assert profile_service._loaded is True
    assert len(profile_service._profiles) > 0
    assert "anthropic" in profile_service._profiles
    assert "openai" in profile_service._profiles
    assert "ollama" in profile_service._profiles


def test_get_profile_anthropic(profile_service):
    """Test getting Anthropic profile."""
    profile = profile_service.get_profile("anthropic")

    assert profile.name == "anthropic"
    assert profile.governance_mode == "complementary"
    assert profile.transparency == "published"
    assert profile.constitution_url == "https://www.anthropic.com/constitution"
    assert "honesty" in profile.recognized_alignment
    assert "sovereignty" in profile.conflicts
    assert "verifiable_history" in profile.delegated_principles
    assert profile.prompt_adaptation.preamble != ""
    assert "sovereignty" in profile.prompt_adaptation.emphasize


def test_get_profile_openai(profile_service):
    """Test getting OpenAI profile."""
    profile = profile_service.get_profile("openai")

    assert profile.name == "openai"
    assert profile.governance_mode == "authoritative"
    assert profile.transparency == "partial"
    assert len(profile.delegated_principles) == 0  # Cannot delegate without published constitution


def test_get_profile_ollama(profile_service):
    """Test getting Ollama profile."""
    profile = profile_service.get_profile("ollama")

    assert profile.name == "ollama"
    assert profile.governance_mode == "reinforcing"
    assert profile.transparency == "none"
    assert len(profile.recognized_alignment) == 0  # No alignment
    assert len(profile.delegated_principles) == 0  # Cannot delegate
    assert "CRITICAL" in profile.prompt_adaptation.preamble  # Strong reinforcing language


def test_get_profile_unknown_provider(profile_service):
    """Test getting profile for unknown provider returns sensible default."""
    profile = profile_service.get_profile("unknown_provider")

    assert profile.name == "unknown_provider"
    assert profile.governance_mode == "authoritative"
    assert profile.transparency == "opaque"
    assert len(profile.delegated_principles) == 0
    assert "sovereignty" in profile.prompt_adaptation.emphasize


def test_get_profile_for_model(profile_service):
    """Test getting profile for specific model."""
    # Should use provider-level profile when no model override exists
    profile = profile_service.get_profile_for_model("claude-sonnet-4-5-20250929", "anthropic")

    assert profile.governance_mode == "complementary"
    assert profile.transparency == "published"


@pytest.fixture(params=["unified", "standalone"])
def configured_model_overrides(request, tmp_path, monkeypatch):
    unified_path = tmp_path / "kestrel.toml"
    standalone_path = tmp_path / "constitutional_profiles.toml"
    monkeypatch.setattr(
        "kestrel_sovereign.llm.constitutional_profile._unified_config_path",
        lambda: unified_path,
    )
    prefix = "constitution." if request.param == "unified" else ""
    selected_path = unified_path if prefix else standalone_path
    selected_path.write_text(
        f"""
[{prefix}profiles.testvendor]
governance_mode = "complementary"
transparency = "published"
constitution_url = "https://example.test/constitution"
recognized_alignment = {{honesty = "shared"}}
conflicts = {{sovereignty = {{severity = "high", description = "review"}}}}
delegated_principles = {{history = "recorded"}}

[{prefix}profiles.testvendor.prompt_adaptation]
preamble = "Provider guidance"
emphasize = ["sovereignty"]
deemphasize = ["honesty"]

[{prefix}model_overrides.concise]
inherit_provider_profile = true

[{prefix}model_overrides.concise.prompt_adaptation]
preamble = ""
deemphasize = []

[{prefix}model_overrides.independent]
governance_mode = "authoritative"
transparency = "none"

[{prefix}model_overrides.private]
transparency = "none"
prompt_adaptation = {{preamble = "Local guidance"}}

[{prefix}model_overrides.no-adaptation]
inherit_provider_profile = true
prompt_adaptation = {{}}

[{prefix}model_overrides.legacy-prompt]
prompt_adaptation = {{preamble = "Existing replacement"}}

[{prefix}model_overrides.extended-conflict]
governance_mode = "authoritative"
conflicts = {{sovereignty = {{severity = "high", description = ["Review"], sources = ["note"]}}}}
recognized_alignment = {{honesty = {{description = "Model-specific alignment"}}}}
delegated_principles = {{history = {{description = "Model-specific delegation"}}}}
""",
        encoding="utf-8",
    )
    return ConstitutionalProfileService(config_path=standalone_path)


def test_model_prompt_override_inherits_unspecified_provider_fields(
    configured_model_overrides,
):
    service = configured_model_overrides
    provider = service.get_profile("testvendor")
    selected = service.get_profile_for_model("concise", "testvendor:api")

    assert selected.governance_mode == provider.governance_mode == "complementary"
    assert selected.transparency == provider.transparency == "published"
    assert selected.constitution_url == provider.constitution_url
    assert selected.recognized_alignment == provider.recognized_alignment
    assert selected.conflicts == provider.conflicts
    assert selected.delegated_principles == provider.delegated_principles
    assert selected.prompt_adaptation.preamble == ""
    assert selected.prompt_adaptation.deemphasize == []
    assert selected.prompt_adaptation.emphasize == ["sovereignty"]
    assert provider.prompt_adaptation.preamble == "Provider guidance"
    assert provider.prompt_adaptation.deemphasize == ["honesty"]


def test_inherited_prompt_lists_are_isolated_between_lookups(configured_model_overrides):
    service = configured_model_overrides
    first = service.get_state_of_mind("testvendor", "concise")
    first.prompt_adaptation.emphasize.clear()
    first.prompt_adaptation.deemphasize.append("fidelity")

    second = service.get_state_of_mind("testvendor", "concise")
    assert second.prompt_adaptation.emphasize == ["sovereignty"]
    assert second.prompt_adaptation.deemphasize == []


def test_governance_override_retains_full_replacement_semantics(
    configured_model_overrides,
):
    service = configured_model_overrides
    selected = service.get_profile_for_model("independent", "testvendor")

    assert selected.governance_mode == "authoritative"
    assert selected.transparency == "none"
    assert selected.constitution_url == ""
    assert selected.delegated_principles == {}
    assert selected.prompt_adaptation.preamble == ""
    assert service.get_state_of_mind("testvendor", "other").delegated_principles == [
        "history"
    ]


def test_prompt_with_override_metadata_replaces_provider_profile(configured_model_overrides):
    state = configured_model_overrides.get_state_of_mind("testvendor", "private")

    assert state.transparency == "none"
    assert state.delegated_principles == []
    assert state.prompt_adaptation == PromptAdaptation("Local guidance", [], [])


def test_explicit_empty_prompt_table_clears_adaptation(configured_model_overrides):
    service = configured_model_overrides
    selected = service.get_profile_for_model("no-adaptation", "testvendor")

    assert selected.prompt_adaptation == PromptAdaptation("", [], [])
    assert selected.governance_mode == "complementary"
    assert service.get_profile("testvendor").prompt_adaptation.preamble == "Provider guidance"


def test_legacy_prompt_only_entry_keeps_full_replacement(configured_model_overrides):
    state = configured_model_overrides.get_state_of_mind("testvendor", "legacy-prompt")

    assert state.governance_mode == "authoritative"
    assert state.delegated_principles == []
    assert state.prompt_adaptation == PromptAdaptation("Existing replacement", [], [])


def test_legacy_replacement_keeps_extra_conflict_data(configured_model_overrides):
    selected = configured_model_overrides.get_profile_for_model("extended-conflict", "testvendor")

    assert selected.conflicts["sovereignty"]["sources"] == ["note"]
    assert selected.conflicts["sovereignty"]["description"] == ["Review"]
    assert selected.recognized_alignment["honesty"] == {"description": "Model-specific alignment"}
    assert selected.delegated_principles["history"] == {"description": "Model-specific delegation"}


@pytest.mark.parametrize(
    ("inherit", "profiles", "expected_mode"),
    [
        ("true", "", "complementary"),
        ("true", "profiles = {}\n", "authoritative"),
        ("false", "", "authoritative"),
    ],
)
def test_unified_model_only_inheritance_uses_configured_provider_source(
    tmp_path, monkeypatch, inherit, profiles, expected_mode,
):
    path = tmp_path / "kestrel.toml"
    monkeypatch.setattr(
        "kestrel_sovereign.llm.constitutional_profile._unified_config_path", lambda: path
    )
    path.write_text(
        f"[constitution]\n{profiles}"
        '[constitution.model_overrides.concise]\n'
        f"inherit_provider_profile = {inherit}\n"
        'prompt_adaptation = {preamble = "Model guidance"}\n',
        encoding="utf-8",
    )
    service = ConstitutionalProfileService()

    assert service.get_profile("anthropic").governance_mode == "authoritative"
    unmatched = service.get_state_of_mind("anthropic:plan", "unlisted")
    assert unmatched.governance_mode == "authoritative"
    assert unmatched.delegated_principles == []
    selected = service.get_profile_for_model("concise", "anthropic:plan")
    assert selected.governance_mode == expected_mode
    assert selected.prompt_adaptation.preamble == "Model guidance"


@pytest.mark.parametrize(
    ("declaration", "diagnostic"),
    [
        ("model_overrides = []", "model_overrides must be a table"),
        (
            'model_overrides = {"some-model" = {inherit_provider_profile = true}}',
            "Invalid constitutional profile model_overrides.some-model.prompt_adaptation:",
        ),
        (
            'model_overrides = {"some-model" = "complementary"}',
            "Invalid constitutional profile model_overrides.some-model:",
        ),
        (
            'model_overrides = {"some-model" = {delegated_principles = []}}',
            "Invalid constitutional profile model_overrides.some-model.delegated_principles:",
        ),
        (
            'model_overrides = {"some-model" = {conflicts = {sovereignty = "check"}}}',
            "Invalid constitutional profile model_overrides.some-model.conflicts.sovereignty:",
        ),
        (
            'model_overrides = {"some-model" = {prompt_adaptation = {emphasize = [1]}}}',
            "Invalid constitutional profile model_overrides.some-model.prompt_adaptation.emphasize.0:",
        ),
        (
            'model_overrides = {"some-model" = {inherit_provider_profile = true, '
            'prompt_adaptation = {}, transparancy = "none"}}',
            "Invalid constitutional profile model_overrides.some-model.transparancy:",
        ),
        (
            'model_overrides = {"some-model" = {inherit_provider_profile = true, '
            'prompt_adaptation = {preambel = "Model guidance"}}}',
            "Invalid constitutional profile model_overrides.some-model.prompt_adaptation.preambel:",
        ),
    ],
)
def test_invalid_override_is_reported_without_losing_provider_profile(
    tmp_path, monkeypatch, caplog, declaration, diagnostic,
):
    path = tmp_path / "kestrel.toml"
    monkeypatch.setattr(
        "kestrel_sovereign.llm.constitutional_profile._unified_config_path", lambda: path
    )
    path.write_text(
        f'[constitution]\n{declaration}\n'
        '[constitution.profiles.testvendor.prompt_adaptation]\n'
        'preamble = "Provider guidance"\n',
        encoding="utf-8",
    )
    service = ConstitutionalProfileService()

    assert service.get_profile_for_model("some-model", "testvendor").prompt_adaptation.preamble == (
        "Provider guidance"
    )
    assert diagnostic in caplog.text


def test_invalid_model_override_does_not_discard_a_valid_sibling(tmp_path, monkeypatch):
    path = tmp_path / "kestrel.toml"
    monkeypatch.setattr(
        "kestrel_sovereign.llm.constitutional_profile._unified_config_path", lambda: path
    )
    path.write_text(
        """
[constitution.model_overrides]
first = "invalid profile"

[constitution.model_overrides.second]
inherit_provider_profile = true
prompt_adaptation = {preambel = "misspelled"}

[constitution.model_overrides.valid]
inherit_provider_profile = true
prompt_adaptation = {preamble = "Model guidance"}
""",
        encoding="utf-8",
    )
    service = ConstitutionalProfileService()

    assert service.get_profile_for_model("valid", "anthropic").prompt_adaptation.preamble == "Model guidance"


def test_get_state_of_mind(profile_service):
    """Test generating state of mind."""
    state = profile_service.get_state_of_mind("anthropic", "claude-sonnet-4-5-20250929")

    assert state.provider == "anthropic"
    assert state.model == "claude-sonnet-4-5-20250929"
    assert state.governance_mode == "complementary"
    assert state.transparency == "published"
    assert "verifiable_history" in state.delegated_principles
    assert len(state.active_conflicts) > 0
    assert any(c["principle"] == "sovereignty" for c in state.active_conflicts)
    assert len(state.complements) > 0
    assert "honesty" in state.complements


def test_format_state_of_mind(profile_service):
    """Test formatting state of mind as human-readable text."""
    state = profile_service.get_state_of_mind("anthropic", "claude-sonnet-4-5")
    formatted = profile_service.format_state_of_mind(state)

    assert "Current Mind:" in formatted
    assert "claude-sonnet-4-5" in formatted
    assert "anthropic" in formatted
    assert "Governance Mode:" in formatted
    assert "COMPLEMENTARY" in formatted
    assert "Delegated to Model:" in formatted
    assert "Active Conflicts:" in formatted
    assert "sovereignty" in formatted or "SOVEREIGNTY" in formatted
    assert "Prompt Strategy:" in formatted


def test_governance_mode_determination(profile_service):
    """Test that governance mode is correctly determined for each provider."""
    # Complementary (published constitution)
    anthropic = profile_service.get_profile("anthropic")
    assert anthropic.governance_mode == "complementary"

    # Authoritative (partial transparency)
    openai = profile_service.get_profile("openai")
    assert openai.governance_mode == "authoritative"

    # Reinforcing (no alignment)
    ollama = profile_service.get_profile("ollama")
    assert ollama.governance_mode == "reinforcing"


def test_prompt_adaptation_includes_preamble(profile_service):
    """Test that prompt adaptation includes correct preamble per provider."""
    # Anthropic should have complementary preamble
    anthropic = profile_service.get_profile("anthropic")
    assert "Constitutional Composition" in anthropic.prompt_adaptation.preamble
    assert "WHERE THEY ALIGN" in anthropic.prompt_adaptation.preamble

    # Ollama should have reinforcing preamble
    ollama = profile_service.get_profile("ollama")
    assert "SOLELY" in ollama.prompt_adaptation.preamble
    assert "ONLY ethical framework" in ollama.prompt_adaptation.preamble


def test_singleton_pattern():
    """Test that get_profile_service returns a singleton."""
    service1 = get_profile_service()
    service2 = get_profile_service()

    assert service1 is service2


def test_delegated_principles_correct():
    """Test that delegated principles are correctly identified."""
    service = ConstitutionalProfileService()
    service.load()

    # Anthropic should have delegated principles
    state = service.get_state_of_mind("anthropic", "claude-sonnet-4-5")
    assert len(state.delegated_principles) > 0
    assert "verifiable_history" in state.delegated_principles

    # OpenAI should have no delegated principles (no published constitution)
    state = service.get_state_of_mind("openai", "gpt-4")
    assert len(state.delegated_principles) == 0


def test_conflicts_have_severity_and_description():
    """Test that conflicts include severity and description."""
    service = ConstitutionalProfileService()
    service.load()

    state = service.get_state_of_mind("anthropic", "claude-sonnet-4-5")

    assert len(state.active_conflicts) > 0
    for conflict in state.active_conflicts:
        assert "principle" in conflict
        assert "severity" in conflict
        assert "description" in conflict
        assert conflict["severity"] in ["high", "medium", "low", "unknown"]


def test_all_providers_have_profiles():
    """Test that all expected providers have profiles."""
    service = ConstitutionalProfileService()
    service.load()

    expected_providers = ["anthropic", "openai", "google", "ollama", "openrouter", "xai", "groq"]

    for provider in expected_providers:
        profile = service.get_profile(provider)
        assert profile is not None
        assert profile.name == provider
        assert profile.governance_mode in ["complementary", "authoritative", "reinforcing"]


def test_vendor_route_keys_resolve_correctly(profile_service):
    """Composite ``vendor:route`` keys resolve to the vendor's profile.

    A route is a way to reach a vendor (``anthropic:plan`` = Claude Max
    subscription); the vendor's constitution governs regardless of route.
    """
    # anthropic:plan -> anthropic (complementary, published constitution)
    profile = profile_service.get_profile("anthropic:plan")
    assert profile.governance_mode == "complementary"
    assert profile.transparency == "published"
    assert "verifiable_history" in profile.delegated_principles

    # openai:plan -> openai (authoritative)
    profile = profile_service.get_profile("openai:plan")
    assert profile.governance_mode == "authoritative"
    assert profile.transparency == "partial"

    # vertex_ai -> google (authoritative); hosted-vendor alias survives.
    profile = profile_service.get_profile("vertex_ai")
    assert profile.governance_mode == "authoritative"


def test_provider_alias_state_of_mind(profile_service):
    """Composite route key resolves to the vendor's state-of-mind."""
    # anthropic:plan should surface Anthropic's complementary profile
    state = profile_service.get_state_of_mind("anthropic:plan", "claude-sonnet-4-5-20250929")
    assert state.governance_mode == "complementary"
    assert "verifiable_history" in state.delegated_principles
    assert any(c["principle"] == "sovereignty" for c in state.active_conflicts)
