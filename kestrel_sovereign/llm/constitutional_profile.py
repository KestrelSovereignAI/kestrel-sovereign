"""
Constitutional Profile Service

Manages constitutional recognition for LLM providers. Enables Constitutional Composition:
recognizing worthy model constitutions as part of effective governance while maintaining
Kestrel Constitution supremacy.
"""
import logging
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

try:
    import tomllib
except ImportError:
    import tomli as tomllib

logger = logging.getLogger(__name__)

# Default config path (individual file for backward compat)
DEFAULT_PROFILES_PATH = Path(__file__).parent.parent / "constitutional_profiles.toml"

# Unified config path (preferred). Resolved lazily via the paths module so
# pip-installed users get their KESTREL_HOME / ~/.kestrel project root
# instead of CWD (which may be wherever they launched the process from).
def _unified_config_path() -> Path:
    from kestrel_sovereign.paths import project_dir
    return project_dir() / "kestrel.toml"


@dataclass
class PromptAdaptation:
    """Prompt adaptation strategy for a constitutional profile."""
    preamble: str
    emphasize: List[str]
    deemphasize: List[str]


@dataclass
class ConstitutionalProfile:
    """Constitutional profile for a provider or model."""
    name: str
    governance_mode: str  # complementary | authoritative | reinforcing
    transparency: str  # published | partial | opaque | none
    constitution_url: str
    recognized_alignment: Dict[str, Any]
    conflicts: Dict[str, Dict[str, Any]]
    delegated_principles: Dict[str, Any]
    prompt_adaptation: PromptAdaptation


@dataclass
class StateOfMind:
    """Current constitutional governance state for an agent."""
    provider: str
    model: str
    governance_mode: str
    transparency: str
    delegated_principles: List[str]
    active_conflicts: List[Dict[str, str]]
    complements: List[str]
    prompt_adaptation: PromptAdaptation


class _PromptOverride(TypedDict, total=False):
    preamble: str
    emphasize: list[str]
    deemphasize: list[str]


class _ConflictOverride(TypedDict, total=False):
    severity: str


class _ModelOverride(TypedDict, total=False):
    inherit_provider_profile: bool
    governance_mode: str
    transparency: str
    constitution_url: str
    recognized_alignment: dict[str, Any]
    conflicts: dict[str, _ConflictOverride]
    delegated_principles: dict[str, Any]
    prompt_adaptation: _PromptOverride


_MODEL_OVERRIDE_ADAPTER = TypeAdapter(_ModelOverride)


class ConstitutionalProfileService:
    """
    Service for managing constitutional profiles.

    Loads profiles from constitutional_profiles.toml and provides lookup
    by provider/model. Follows ModelCatalogService pattern (lazy-load singleton).
    """

    # Maps vendor names (and legacy hosted-vendor aliases) to the constitutional
    # profile key that governs their weights. Not "pseudo-provider" entries —
    # those are gone. Entries here only exist because the profile author covers
    # multiple vendors with a single profile (e.g. Vertex AI serves Gemini,
    # so its profile is the Google one).
    VENDOR_TO_PROFILE: Dict[str, str] = {
        "vertex_ai": "google",
        "gemini": "google",
        "azure_openai": "openai",
        "runpod": "ollama",     # RunPod typically runs open-weights models.
        "together": "ollama",
        "fireworks": "ollama",
    }

    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize the profile service.

        Args:
            config_path: Path to constitutional_profiles.toml (default: project root)
        """
        self.config_path = config_path or DEFAULT_PROFILES_PATH
        self._config: Dict = {}
        self._profiles: Dict[str, ConstitutionalProfile] = {}
        self._standalone_inheritance_profiles: Dict[str, ConstitutionalProfile] = {}
        self._model_overrides: Dict[str, Dict[str, Any]] = {}
        self._loaded = False

    def load(self) -> None:
        """Load configuration from TOML file.

        Tries unified kestrel.toml first, falls back to constitutional_profiles.toml.
        """
        config_source = None

        # Try unified config first
        unified_path = _unified_config_path()
        if unified_path.exists():
            try:
                with open(unified_path, "rb") as f:
                    unified_data = tomllib.load(f)

                # Extract constitution section
                if "constitution" in unified_data:
                    self._config = unified_data["constitution"]
                    config_source = "kestrel.toml"
                    logger.debug("Loading constitutional profiles from unified kestrel.toml")
            except Exception as e:
                logger.warning(f"Error loading from unified config, falling back: {e}")

        # Fall back to individual file if unified config not found/failed
        if not config_source:
            if not self.config_path.exists():
                logger.warning(f"Constitutional profiles not found at {self.config_path}, using defaults")
                self._loaded = True
                return

            try:
                with open(self.config_path, "rb") as f:
                    self._config = tomllib.load(f)
                config_source = str(self.config_path)

                # Log deprecation warning if unified config exists
                if _unified_config_path().exists():
                    logger.warning(
                        "DEPRECATION: Loading from 'constitutional_profiles.toml' directly. "
                        "Consider migrating to unified 'kestrel.toml' configuration. "
                        "Individual config files will be removed in a future version."
                    )
            except Exception as e:
                logger.error(f"Failed to load constitutional profiles: {e}")
                self._loaded = True
                return

        try:
            self._model_overrides = self._parse_model_overrides(
                self._config.get("model_overrides", {})
            )
            for provider, config in self._config.get("profiles", {}).items():
                self._profiles[provider] = self._parse_profile(provider, config)

            self._standalone_inheritance_profiles = {}
            if (
                config_source == "kestrel.toml"
                and "profiles" not in self._config
                and any(
                    override.get("inherit_provider_profile")
                    for override in self._model_overrides.values()
                )
                and self.config_path.exists()
            ):
                # Only opted-in models can use these bases. Putting them in
                # _profiles would change governance for unlisted models too.
                with self.config_path.open("rb") as fallback:
                    profiles_config = tomllib.load(fallback).get("profiles", {})
                self._standalone_inheritance_profiles = {
                    provider: self._parse_profile(provider, config)
                    for provider, config in profiles_config.items()
                }

            self._loaded = True
            logger.info(f"Loaded {len(self._profiles)} constitutional profiles from {config_source}")

        except Exception as e:
            logger.error(f"Failed to parse constitutional profiles: {e}")
            self._loaded = True  # Mark as loaded to avoid retry loops

    @staticmethod
    def _parse_model_overrides(overrides: object) -> Dict[str, Dict[str, Any]]:
        """Report invalid entries at load without discarding valid siblings."""
        if not isinstance(overrides, dict):
            logger.error(
                "Invalid constitutional profile configuration: model_overrides must be a table"
            )
            return {}

        result = {}
        for model, override in overrides.items():
            try:
                validated = _MODEL_OVERRIDE_ADAPTER.validate_python(override, strict=True)
            except ValidationError as error:
                detail = error.errors(include_url=False, include_input=False)[0]
                field = ".".join(map(str, ("model_overrides", model, *detail["loc"])))
                logger.error("Invalid constitutional profile %s: %s", field, detail["msg"])
                continue
            if validated.get("inherit_provider_profile"):
                if "prompt_adaptation" not in validated:
                    logger.error(
                        "Invalid constitutional profile model_overrides.%s.prompt_adaptation: "
                        "inherit_provider_profile requires a prompt_adaptation table",
                        model,
                    )
                    continue
                unexpected = override.keys() - {"inherit_provider_profile", "prompt_adaptation"}
                unexpected.update(
                    f"prompt_adaptation.{key}"
                    for key in override["prompt_adaptation"].keys()
                    - validated["prompt_adaptation"].keys()
                )
                if unexpected:
                    logger.error(
                        "Invalid constitutional profile model_overrides.%s.%s: "
                        "inherit_provider_profile only accepts supported prompt fields",
                        model, min(unexpected),
                    )
                    continue
            # Validate the fields Core reads without losing extension metadata.
            result[model] = override
        return result

    def _parse_profile(self, name: str, config: Mapping[str, Any]) -> ConstitutionalProfile:
        """Parse a profile from TOML config."""
        prompt_config = config.get("prompt_adaptation", {})
        prompt_adaptation = PromptAdaptation(
            preamble=prompt_config.get("preamble", ""),
            emphasize=prompt_config.get("emphasize", []),
            deemphasize=prompt_config.get("deemphasize", [])
        )

        return ConstitutionalProfile(
            name=name,
            governance_mode=config.get("governance_mode", "authoritative"),
            transparency=config.get("transparency", "opaque"),
            constitution_url=config.get("constitution_url", ""),
            recognized_alignment=config.get("recognized_alignment", {}),
            conflicts=config.get("conflicts", {}),
            delegated_principles=config.get("delegated_principles", {}),
            prompt_adaptation=prompt_adaptation
        )

    def _ensure_loaded(self) -> None:
        """Ensure configuration is loaded."""
        if not self._loaded:
            self.load()

    def _resolve_provider(self, provider: str) -> str:
        """Map a vendor (or ``"vendor:route"`` composite) to a profile key.

        Route suffix is ignored — the vendor's constitution governs regardless
        of the route used to reach it.
        """
        if provider and ":" in provider:
            provider = provider.split(":", 1)[0]
        return self.VENDOR_TO_PROFILE.get(provider, provider)

    def get_profile(self, provider: str) -> ConstitutionalProfile:
        """
        Get constitutional profile for a provider.

        Args:
            provider: Provider name (e.g., "anthropic", "openai", "claude_plan")

        Returns:
            ConstitutionalProfile for the provider, or a default profile if not found
        """
        self._ensure_loaded()

        canonical = self._resolve_provider(provider)
        if canonical in self._profiles:
            return self._profiles[canonical]

        # Return sensible default for unknown providers
        logger.warning(f"No constitutional profile for provider '{provider}', using default")
        return ConstitutionalProfile(
            name=provider,
            governance_mode="authoritative",
            transparency="opaque",
            constitution_url="",
            recognized_alignment={},
            conflicts={},
            delegated_principles={},
            prompt_adaptation=PromptAdaptation(
                preamble="You are governed by the Kestrel Constitution below. This is your authoritative ethical framework.",
                emphasize=["sovereignty", "honesty", "fidelity", "data_sanctity"],
                deemphasize=[]
            )
        )

    def get_profile_for_model(self, model_id: str, provider: str) -> ConstitutionalProfile:
        """
        Get constitutional profile for a specific model.

        With inherit_provider_profile enabled, prompt overrides inherit omitted
        prompt fields and the provider's governance profile. An empty prompt
        table clears the adaptation. Existing overrides replace the profile.

        Args:
            model_id: Full model ID (e.g., "claude-sonnet-4-5-20250929")
            provider: Provider name (e.g., "anthropic")

        Returns:
            ConstitutionalProfile with model-specific overrides applied
        """
        self._ensure_loaded()
        override = self._model_overrides.get(model_id)
        if not override:
            return self.get_profile(provider)

        name = f"{provider}:{model_id}"
        if not override.get("inherit_provider_profile"):
            if "governance_mode" in override or "prompt_adaptation" in override:
                return self._parse_profile(name, override)
            return self.get_profile(provider)

        base_profile = self._standalone_inheritance_profiles.get(self._resolve_provider(provider))
        if base_profile is None:
            base_profile = self.get_profile(provider)
        config = asdict(base_profile)
        prompt_override = deepcopy(override["prompt_adaptation"])
        config["prompt_adaptation"] = (
            {**config["prompt_adaptation"], **prompt_override} if prompt_override else {}
        )
        return self._parse_profile(name, config)

    def get_state_of_mind(self, provider: str, model: str) -> StateOfMind:
        """
        Generate StateOfMind descriptor for current provider/model.

        Args:
            provider: Provider name
            model: Model ID

        Returns:
            StateOfMind with governance details
        """
        profile = self.get_profile_for_model(model, provider)

        # Extract delegated principles as list
        delegated_principles = list(profile.delegated_principles.keys())

        # Extract active conflicts
        active_conflicts = [
            {
                "principle": key,
                "severity": conflict.get("severity", "unknown"),
                "description": conflict.get("description", "")
            }
            for key, conflict in profile.conflicts.items()
        ]

        # Extract complements (from recognized alignment)
        complements = list(profile.recognized_alignment.keys())

        return StateOfMind(
            provider=provider,
            model=model,
            governance_mode=profile.governance_mode,
            transparency=profile.transparency,
            delegated_principles=delegated_principles,
            active_conflicts=active_conflicts,
            complements=complements,
            prompt_adaptation=profile.prompt_adaptation
        )

    def format_state_of_mind(self, state: StateOfMind) -> str:
        """
        Format StateOfMind as human-readable text.

        Args:
            state: StateOfMind to format

        Returns:
            Formatted string for display
        """
        lines = []
        lines.append(f"Current Mind: {state.model} via {state.provider}")
        lines.append(f"Governance Mode: {state.governance_mode.upper()} ({state.transparency} constitution)")
        lines.append("")

        if state.delegated_principles:
            lines.append("Delegated to Model:")
            for principle in state.delegated_principles:
                lines.append(f"  ✓ {principle}")
            lines.append("")

        if state.active_conflicts:
            lines.append("Active Conflicts:")
            for conflict in state.active_conflicts:
                severity = conflict['severity'].upper()
                lines.append(f"  ⚠ {severity}: {conflict['principle']}")
                lines.append(f"    → {conflict['description']}")
            lines.append("")

        if state.complements:
            lines.append("Model Alignment Complements:")
            for complement in state.complements:
                lines.append(f"  + {complement}")
            lines.append("")

        lines.append("Prompt Strategy:")
        if state.prompt_adaptation.emphasize:
            lines.append(f"  Emphasizing: {', '.join(state.prompt_adaptation.emphasize)}")
        if state.prompt_adaptation.deemphasize:
            lines.append(f"  Delegating: {', '.join(state.prompt_adaptation.deemphasize)}")

        return "\n".join(lines)


# Global singleton instance
_profile_service: Optional[ConstitutionalProfileService] = None


def get_profile_service() -> ConstitutionalProfileService:
    """Get or create the global profile service instance."""
    global _profile_service
    if _profile_service is None:
        _profile_service = ConstitutionalProfileService()
    return _profile_service
