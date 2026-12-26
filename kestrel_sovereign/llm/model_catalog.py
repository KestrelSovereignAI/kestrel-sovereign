"""
Model Catalog Service

Manages manual overrides (hidden, categories, context limits) from model_catalog.toml
and a discovery cache (model_discovery_cache.json) for fast startup.

The TOML file contains ONLY data that APIs don't provide reliably.
Everything else comes from API discovery.
"""
import json
import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

try:
    import tomllib
except ImportError:
    import tomli as tomllib

from .model_metadata import ModelInfo, ModelCategory, ModelPricing, ModelPricingError


# ID fragments that signal a dated snapshot (vendor-specific pinned version):
#   * `...-20250929` — ISO-date suffix (Anthropic-style)
#   * `...-2026-03-17` — dashed-date suffix (OpenAI-style dated releases)
#   * `...-0613`, `...-1106` — MMDD snapshots (older OpenAI)
#   * `...-preview-MMDD` — dated preview tags
#
# Pattern is purely structural; no specific model IDs are encoded.
_DATE_SUFFIX_RE = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2}|\d{4})$")


def _strip_date_suffix(model_id: str) -> str:
    """Return the lineage root for an ID by stripping trailing date snapshots."""
    return _DATE_SUFFIX_RE.sub("", model_id)


def _has_date_suffix(model_id: str) -> bool:
    return bool(_DATE_SUFFIX_RE.search(model_id))


def _mark_canonical_aliases(models: List[ModelInfo]) -> None:
    """Mark each model's ``is_canonical_alias`` using lineage analysis.

    Within a vendor, an ID is a *canonical alias* when it has no date suffix
    and another ID exists whose date-stripped form equals it. That's the
    vendor's moving pointer to the current default in that lineage.

    Pure string analysis — no per-model IDs are embedded anywhere.
    """
    by_vendor: dict[str, list[ModelInfo]] = defaultdict(list)
    for m in models:
        by_vendor[m.provider].append(m)

    for vendor_models in by_vendor.values():
        # Lineage root -> set of models sharing that root.
        lineages: dict[str, list[ModelInfo]] = defaultdict(list)
        for m in vendor_models:
            lineages[_strip_date_suffix(m.id)].append(m)

        for root, members in lineages.items():
            if len(members) < 2:
                continue
            # Canonical = no date suffix in the ID. We mark the alias so the
            # featuring pass can prefer it over its dated snapshots, but we do
            # NOT feature it here: "undated lineage root" is a forever-true
            # structural fact, so auto-featuring on it alone floats stale roots
            # (gpt-3.5-turbo, gpt-4) into the dropdown indefinitely. Featuring
            # is recency-gated in ``_apply_recency_visibility``. (#2015)
            undated = [m for m in members if not _has_date_suffix(m.id)]
            for m in undated:
                m.is_canonical_alias = True


# Tokens that mark a model as a preview/experimental cut rather than a GA
# release. Preview models are never featured (still selectable under "show
# all"). Purely lexical — no specific IDs.
_PREVIEW_TOKENS = ("preview", "beta", "experimental", "-exp", "exp-")


def _is_previewish(model: ModelInfo) -> bool:
    blob = f"{model.id} {model.display_name or ''}".lower()
    return any(tok in blob for tok in _PREVIEW_TOKENS)


def _created_key(created_at: Optional[str]) -> tuple[int, ...]:
    """Comparable recency key (ascending = oldest first) from a provider
    timestamp. Handles both unix-epoch strings (OpenAI ``created``) and ISO
    datetimes (Anthropic ``created_at``). Naming-agnostic — reads the
    provider-supplied timestamp, never the model id. Missing/garbage → all
    zeros, which sorts oldest. (#2015)
    """
    numbers = [int(part) for part in re.findall(r"\d+", created_at or "")]
    return tuple((numbers + [0] * 6)[:6])


# Pattern-based category inference for vendors whose model-list API does not
# return a category (OpenAI, Anthropic). Each entry: substrings that, when
# present in the id, imply a non-chat category. Checked only as a FALLBACK —
# an explicit catalog ``[categories]`` entry always wins. (#2015)
_CATEGORY_ID_PATTERNS: tuple[tuple[ModelCategory, tuple[str, ...]], ...] = (
    (ModelCategory.EMBEDDING, ("embedding", "embed", "text-embedding")),
    (ModelCategory.IMAGE, ("dall-e", "dalle", "-image", "image-", "gpt-image", "video", "imagine")),
    # Realtime/voice/transcription/TTS are audio-surface models, not chat.
    (ModelCategory.AUDIO, ("tts", "whisper", "transcribe", "realtime", "audio", "speech")),
)


def _infer_category_from_id(model_id: str) -> Optional[ModelCategory]:
    low = model_id.lower()
    for category, tokens in _CATEGORY_ID_PATTERNS:
        if any(tok in low for tok in tokens):
            return category
    return None


def _apply_recency_visibility(
    models: List[ModelInfo],
    *,
    featured_per_vendor: int,
    deprecate_after_days: int,
    explicit_featured: Optional[Dict[str, Set[str]]] = None,
) -> None:
    """Compute ``is_featured`` / ``is_deprecated`` from provider-supplied
    recency + category, per vendor. This replaces "feature every undated
    lineage root forever" with a recency-gated set that works identically for
    numbered (``gpt-5.5``), codenamed (``claude-opus-4-8``, future
    ``gpt-5.6-sol``), and dated schemes — because it ranks on ``created_at``,
    not on parsing a version out of the id. (#2015)
    """
    from datetime import datetime, timezone

    explicit_featured = explicit_featured or {}
    now = datetime.now(timezone.utc)

    def age_days(created_at: Optional[str]) -> Optional[float]:
        if not created_at:
            return None
        try:
            txt = str(created_at)
            if txt.isdigit():
                ts = datetime.fromtimestamp(int(txt), tz=timezone.utc)
            else:
                ts = datetime.fromisoformat(txt.replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
            return (now - ts).total_seconds() / 86400.0
        except (ValueError, OverflowError, OSError):
            return None

    by_vendor: dict[str, list[ModelInfo]] = defaultdict(list)
    for m in models:
        by_vendor[m.provider].append(m)

    for vendor_models in by_vendor.values():
        chat = [m for m in vendor_models if m.category == ModelCategory.CHAT]

        # Age-based deprecation: a chat model older than the window IS
        # deprecated when a newer chat model exists for the vendor. Models
        # with no timestamp are left alone (can't tell). Description-keyword
        # deprecation from per-model enrichment is preserved (never un-set).
        ages = {id(m): age_days(m.created_at) for m in chat}
        # Age of the NEWEST chat model for the vendor (smallest age). A model is
        # deprecated only when something newer exists — i.e. this model's age
        # exceeds the newest's. Guards against deprecating a vendor's only/oldest
        # line when it simply hasn't shipped recently.
        youngest = min((a for a in ages.values() if a is not None), default=None)
        for m in chat:
            a = ages[id(m)]
            if a is not None and a > deprecate_after_days and youngest is not None and youngest < a:
                m.is_deprecated = True

        # Featured pool: GA chat models that aren't hidden or deprecated.
        pool = [
            m for m in chat
            if not m.is_hidden and not m.is_deprecated and not _is_previewish(m)
        ]
        # Prefer the undated alias over its dated snapshots: drop a dated
        # snapshot when its lineage root is itself in the pool.
        roots_in_pool = {m.id for m in pool if not _has_date_suffix(m.id)}
        pool = [
            m for m in pool
            if not (_has_date_suffix(m.id) and _strip_date_suffix(m.id) in roots_in_pool)
        ]
        # Rank newest-first by provider timestamp; canonical alias breaks ties.
        pool.sort(key=lambda m: (_created_key(m.created_at), not m.is_canonical_alias), reverse=True)
        featured_ids = {m.id for m in pool[:max(0, featured_per_vendor)]}

        for m in vendor_models:
            # Final featured decision is AUTHORITATIVE — recomputed from scratch
            # and set on EVERY model, so stale ``is_featured=True`` carried in
            # from a previous discovery cache or an adapter cannot survive (that
            # is what let gpt-3.5-turbo stay featured on upgrade and bypass the
            # recency cap — codex P2 on #2015). It is the OR of three recomputed
            # signals only:
            #   1. recency top-N for the vendor (the main driver),
            #   2. explicit legacy [featured] TOML membership (operator intent,
            #      re-derived from config — NOT the incoming model flag),
            #   3. real usage (frecency) for an in-category, visible model.
            m.is_featured = (
                m.id in featured_ids
                or m.id in explicit_featured.get(m.provider, frozenset())
                or (m.frecency_score > 0 and not m.is_hidden and m.category == ModelCategory.CHAT)
            )


logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class CatalogPricing:
    """One ``[llm.catalog.pricing]`` entry, as the operator wrote it.

    ``key`` is the model id the entry is written under. An entry that does
    not read as a price keeps its ``error`` instead of a ``pricing``, so a
    call it would have priced reports the broken entry rather than another
    source's price (#4614).
    """

    key: str
    pricing: Optional[ModelPricing]
    error: Optional[str] = None


def _parse_pricing_table(table: object) -> Dict[str, CatalogPricing]:
    """Read ``[llm.catalog.pricing]``: model id -> USD per 1M tokens."""
    if not isinstance(table, dict):
        logger.error("[llm.catalog.pricing] must be a table, got %r; ignored", table)
        return {}
    entries: Dict[str, CatalogPricing] = {}
    for key, value in table.items():
        try:
            entries[key] = CatalogPricing(key=key, pricing=ModelPricing.from_mapping(value))
        except ModelPricingError as error:
            logger.error("[llm.catalog.pricing] %r is invalid: %s", key, error)
            entries[key] = CatalogPricing(key=key, pricing=None, error=str(error))
    return entries


# Default paths
DEFAULT_CATALOG_PATH = Path("model_catalog.toml")
DEFAULT_CACHE_PATH = Path(__file__).parent.parent / "model_discovery_cache.json"

def _read_kestrel_toml_route_caps(
    path: Optional[Path] = None,
) -> Dict[str, int]:
    """Return ``[llm.route_context_caps]`` from ``kestrel.toml`` if present.

    Honors the SAME search order as ``config.load_section('llm')`` so the
    merge picks up the cap regardless of which supported config location
    the operator used:

    1. ``KESTREL_DB_PATH/kestrel.toml`` — agent-specific config (codex
       round 2 P2 on #1506)
    2. project-root ``kestrel.toml`` resolved via ``paths.project_dir``
       (codex round 1 P2 on #1506)

    Best-effort: any I/O error, missing file, missing block, or
    non-integer value degrades to an empty dict + debug log; this helper
    NEVER raises so it can sit on the catalog-load hot path. #1506.

    ``path`` is an injection hook for tests — when set, that single file
    is read and the search order above is bypassed.
    """
    if path is not None:
        candidate_paths = [path]
    else:
        candidate_paths = []
        # Late import to avoid pulling paths.py into model_catalog's
        # already-busy import surface at module-load time.
        from kestrel_sovereign.paths import (
            AGENT_DB_PATH_ENV,
            project_dir,
            runtime_path_env,
        )

        # Mirror config.load_section's order: KESTREL_DB_PATH first.
        db_path = runtime_path_env(AGENT_DB_PATH_ENV)
        if db_path:
            candidate_paths.append(Path(db_path) / "kestrel.toml")
        try:
            candidate_paths.append(project_dir() / "kestrel.toml")
        except Exception as e:
            logger.debug(
                "project_dir resolution failed for kestrel.toml route caps "
                "(%s); falling back to cwd", e
            )
            candidate_paths.append(Path("kestrel.toml"))

    for target in candidate_paths:
        try:
            if not target.exists():
                continue
            with open(target, "rb") as f:
                data = tomllib.load(f)
            block = (data.get("llm") or {}).get("route_context_caps") or {}
            if not isinstance(block, dict):
                logger.debug(
                    "kestrel.toml [llm.route_context_caps] at %s is not a "
                    "table; ignored", target,
                )
                continue
            out: Dict[str, int] = {}
            for k, v in block.items():
                try:
                    out[str(k)] = int(v)
                except (TypeError, ValueError):
                    logger.debug(
                        "kestrel.toml [llm.route_context_caps] %r=%r at %s "
                        "is not an integer; ignored",
                        k, v, target,
                    )
            if out:
                logger.info(
                    "loaded %d route_context_caps from kestrel.toml at %s: %s",
                    len(out), target, out,
                )
                # Use the FIRST kestrel.toml that actually carries the
                # block. Mirrors load_section's "first hit wins" so an
                # agent-specific override at KESTREL_DB_PATH takes
                # precedence over the project-root file.
                return out
        except Exception as e:
            logger.debug(
                "kestrel.toml route_context_caps probe failed at %s (%s); "
                "ignored", target, e,
            )
    return {}


class ModelCatalogService:
    """
    Service for managing model catalog configuration.

    Loads manual overrides from model_catalog.toml:
    - hidden: models to never show
    - categories: embedding/image/audio classification
    - context_limits_override: context window sizes for providers that don't report them
    - display_name_overrides: optional display name fixes
    - pricing: USD per 1M tokens for models whose API reports no price

    Featured status is NOT managed here — it's computed dynamically:
    - Models configured in kestrel.toml [llm] are featured
    - Models recently used (frecency > 0) are featured
    """

    def __init__(self, config_path: Optional[Path] = None, cache_path: Optional[Path] = None):
        """
        Initialize the catalog service.

        Args:
            config_path: Path to model_catalog.toml (default: project root)
            cache_path: Path to model_discovery_cache.json (default: alongside catalog)
        """
        self._use_unified_config = config_path is None
        self.config_path = config_path or DEFAULT_CATALOG_PATH
        self.cache_path = cache_path or DEFAULT_CACHE_PATH
        self._config: Dict = {}
        self._hidden: Dict[str, Set[str]] = {}
        self._categories: Dict[str, Dict[str, List[str]]] = {}
        self._context_limits: Dict[str, int] = {}
        # Route-level per-turn payload caps (#1395). Kept in a dedicated
        # dict, structurally separate from ``_context_limits``, so the
        # route-cap path cannot accidentally pick up a colon-containing
        # bare model entry (Ollama tags share the ``word:word`` shape,
        # so a character heuristic alone is ambiguous — codex round-3
        # P2 on PR #1396).
        self._route_context_caps: Dict[str, int] = {}
        # ``KESTREL_OPENAI_PLAN_CONTEXT_CAP`` and
        # ``KESTREL_ROUTE_CONTEXT_CAP_*`` overrides — kept separate from
        # file-based values so the runtime-discovered layer can beat the
        # file layer without sliding under the operator's explicit env
        # knob. Precedence at lookup: env > discovered > file (highest
        # priority wins).
        self._env_route_context_caps: Dict[str, int] = {}
        # Runtime-discovered route caps from the upstream server's
        # session/thread response (e.g. ``model_context_window`` /
        # ``auto_compact_token_limit`` from codex's ``thread/start``).
        # Ground truth for THIS session under THIS plan, so they take
        # precedence over file-based defaults — but env overrides still
        # beat them so the operator never loses their force-this-value
        # knob.
        self._discovered_route_context_caps: Dict[str, int] = {}
        self._display_names: Dict[str, str] = {}
        # Operator prices (#4614), keyed by model id. See ``get_model_pricing``.
        self._pricing: Dict[str, CatalogPricing] = {}
        self._tool_support: Dict[str, bool] = {}
        # vendor -> {"small": model_id, "medium": ..., "large": ...}
        self._size_tiers: Dict[str, Dict[str, str]] = {}

        # Legacy support: if old-style [featured] section exists, still load it
        self._featured: Dict[str, Set[str]] = {}

        # Visibility dials (#2015) — knobs, NOT maintained model lists. Drive
        # recency-based featuring + age deprecation. Overridable via the
        # ``[visibility]`` section of model_catalog.toml.
        self._featured_per_vendor: int = 8
        self._deprecate_after_days: int = 365

        self._loaded = False

    def load(self) -> None:
        """Load configuration from TOML file."""
        # #1506 codex round 3 P2: when ``model_catalog.toml`` is absent
        # (pip-install, Cloud Run, migrated unified-config deployments
        # that put everything in ``kestrel.toml``), the catalog still
        # needs to honor ``kestrel.toml [llm.route_context_caps]``.
        # Pre-fetch the kestrel.toml caps so they survive the
        # missing-catalog early return below; env overrides further
        # down get a chance to layer on top later if load() proceeds.
        kestrel_toml_caps = _read_kestrel_toml_route_caps()
        if self._use_unified_config:
            from kestrel_sovereign.config import load_config

            self._config = load_config("model_catalog.toml")
        elif self.config_path.exists():
            try:
                with open(self.config_path, "rb") as f:
                    self._config = tomllib.load(f)
            except Exception as e:
                logger.error(f"Failed to load model catalog: {e}")
                self._loaded = True  # Mark as loaded to avoid retry loops
                return

        if not self._config:
            logger.warning(
                f"Model catalog not found at {self.config_path}, using defaults"
            )
            # Even without a catalog file, route caps configured in
            # kestrel.toml + the env-override layer must still apply.
            self._route_context_caps = dict(kestrel_toml_caps)
            self._apply_route_cap_env_overrides()
            self._loaded = True
            return

        try:
            # Parse hidden models
            hidden = self._config.get("hidden", {})
            for provider, models in hidden.items():
                self._hidden[provider] = set(models)

            # Parse categories
            categories = self._config.get("categories", {})
            for category, providers in categories.items():
                self._categories[category] = providers

            # Parse context limits — support both old and new key names
            self._context_limits = (
                self._config.get("context_limits_override", {})
                or self._config.get("context_limits", {})
            )

            # Route-level per-turn payload caps live in a dedicated
            # section so they cannot collide with bare-model entries
            # that happen to contain ``:`` (Ollama tags share that
            # shape — codex round-3 P2 on PR #1396).
            self._route_context_caps = dict(
                self._config.get("route_context_caps", {})
            )

            # #1506: also merge ``[llm.route_context_caps]`` from
            # ``kestrel.toml``. Operators reasonably expect LLM-routing
            # config to live in ``kestrel.toml`` next to route_priority
            # and the vendor.routes blocks. Precedence overall:
            #   1. KESTREL_*_CONTEXT_CAP env vars — highest (applied
            #      via ``_apply_route_cap_env_overrides`` below)
            #   2. ``kestrel.toml [llm.route_context_caps]`` — operator
            #      override (kestrel_toml_caps prefetched above)
            #   3. ``model_catalog.toml [route_context_caps]`` — default
            # Best-effort: any read / parse error degrades to "as if the
            # block were absent" and a debug log, NEVER raises out of
            # ``load()``.
            self._route_context_caps.update(kestrel_toml_caps)

            self._apply_route_cap_env_overrides()

            # Parse display name overrides — support both old and new key names
            self._display_names = (
                self._config.get("display_name_overrides", {})
                or self._config.get("display_names", {})
            )

            # Operator prices (#4614): the canonical pricing for models whose
            # provider reports none. Read by ``call_cost.resolve_model_pricing``.
            self._pricing = _parse_pricing_table(self._config.get("pricing", {}))

            # Parse tool support overrides
            self._tool_support = self._config.get("tool_support", {})

            # Parse size tiers (vendor -> small/medium/large -> model_id).
            # See [size_tiers] in model_catalog.toml — discovery seam for
            # "give me the canonical small / medium / large model for this
            # vendor" without hardcoding model IDs in Python.
            self._size_tiers = self._config.get("size_tiers", {})

            # Legacy: load [featured] if it exists (for backward compat)
            featured = self._config.get("featured", {})
            for provider, models in featured.items():
                self._featured[provider] = set(models)

            # Visibility dials (#2015). Knobs, not lists. Best-effort: a
            # bad value degrades to the default rather than raising.
            visibility = self._config.get("visibility", {}) or {}
            try:
                self._featured_per_vendor = int(
                    visibility.get("featured_per_vendor", self._featured_per_vendor)
                )
            except (TypeError, ValueError):
                pass
            try:
                self._deprecate_after_days = int(
                    visibility.get("deprecate_after_days", self._deprecate_after_days)
                )
            except (TypeError, ValueError):
                pass

            self._loaded = True
            logger.info(f"Loaded model catalog from {self.config_path}")

        except Exception as e:
            logger.error(f"Failed to load model catalog: {e}")
            self._loaded = True  # Mark as loaded to avoid retry loops

    def _apply_route_cap_env_overrides(self) -> None:
        """Apply ``KESTREL_*_CONTEXT_CAP`` env overrides to ``_env_route_context_caps``.

        Mapped from ``KESTREL_ROUTE_CONTEXT_CAP_<VENDOR>_<ROUTE>=<int>`` so
        the operator can tune a route's effective window without editing
        the TOML — useful when ChatGPT-Plus's per-turn cap shifts
        (it's empirical, not advertised by OpenAI).
        ``KESTREL_OPENAI_PLAN_CONTEXT_CAP`` is honored as the documented
        shortcut for the canonical case.

        Lifted out of ``load()`` so both the catalog-file path and the
        missing-catalog defaults path can apply the same env-override
        layer (#1506 codex round 3 P2 — without this, the env overrides
        also vanish whenever the catalog file is absent).

        Stored in a SEPARATE dict from the file-based layer so the
        runtime-discovered layer in ``get_route_context_cap`` can beat
        the file values without sliding under the operator's explicit
        env knob.
        """
        for env_key, env_val in os.environ.items():
            if env_val == "":
                continue
            if env_key == "KESTREL_OPENAI_PLAN_CONTEXT_CAP":
                target_key = "openai:plan"
            elif env_key.startswith("KESTREL_ROUTE_CONTEXT_CAP_"):
                rest = env_key[len("KESTREL_ROUTE_CONTEXT_CAP_"):]
                parts = rest.split("_", 1)
                if len(parts) != 2:
                    continue
                vendor, route = parts
                target_key = f"{vendor.lower()}:{route.lower()}"
            else:
                continue
            try:
                self._env_route_context_caps[target_key] = int(env_val)
                logger.info(
                    "route context cap override from env: %s = %s",
                    target_key, env_val,
                )
            except ValueError:
                logger.warning(
                    "env override %s=%r is not an integer; ignored",
                    env_key, env_val,
                )

    def _ensure_loaded(self) -> None:
        """Ensure configuration is loaded."""
        if not self._loaded:
            self.load()

    def is_featured(self, provider: str, model_id: str) -> bool:
        """Check if a model is in the legacy featured list.

        Note: Featured status is now computed dynamically (configured + MRU).
        This method only checks the legacy [featured] TOML section.
        """
        self._ensure_loaded()
        featured_set = self._featured.get(provider, set())
        return model_id in featured_set

    def is_hidden(self, provider: str, model_id: str) -> bool:
        """Check if a model should be hidden."""
        self._ensure_loaded()
        hidden_set = self._hidden.get(provider, set())
        return model_id in hidden_set

    def get_display_name(self, model_id: str, default: Optional[str] = None) -> str:
        """Get display name override for a model."""
        self._ensure_loaded()
        return self._display_names.get(model_id, default or model_id)

    def _get_explicit_category(self, provider: str, model_id: str) -> Optional[ModelCategory]:
        """
        Get category only if model is explicitly listed in catalog.

        Returns None if model is not in any category list.
        This allows adapters to preserve their own detection logic.
        """
        self._ensure_loaded()

        for category_name in ["embedding", "image", "audio", "completion"]:
            category_config = self._categories.get(category_name, {})
            provider_models = category_config.get(provider, [])
            if model_id in provider_models:
                return ModelCategory(category_name)

        return None

    def get_category(self, provider: str, model_id: str) -> ModelCategory:
        """
        Determine the category of a model.

        Checks embedding, image, and audio categories in config.
        Defaults to CHAT if not found in any explicit category list.
        """
        self._ensure_loaded()

        explicit = self._get_explicit_category(provider, model_id)
        if explicit is not None:
            return explicit

        return ModelCategory.CHAT

    def set_discovered_route_context_cap(
        self, model_id: str, cap: int
    ) -> None:
        """Record a runtime-discovered per-turn cap from the upstream
        server (e.g. codex's ``thread/start`` ``model_context_window``).

        Stored separately from the static config layers so the
        operator's env-var override remains the highest priority knob,
        but the discovered value otherwise wins over file-based
        defaults (which are guesses calibrated to the previous tier).
        Best-effort: a non-int ``cap`` is silently dropped.
        """
        self._ensure_loaded()
        try:
            self._discovered_route_context_caps[str(model_id)] = int(cap)
        except (TypeError, ValueError):
            logger.debug(
                "discovered route cap for %r was non-integer (%r); ignored",
                model_id, cap,
            )

    def clear_discovered_route_context_caps(self) -> None:
        """Wipe the runtime-discovered cap layer.

        Useful for tests and for forcing a re-discover on the next
        session (e.g. after a subscription tier change). Not exposed
        as user surface — operators should set the env override knob
        instead to force a specific value.
        """
        self._discovered_route_context_caps.clear()

    def get_matched_route_cap_key(self, model_id: str) -> Optional[str]:
        """Return the route key that ``get_route_context_cap`` would
        match on, across ALL layers (env / discovered / file). Used by
        the context-status endpoint to show the route NAME alongside
        the cap value even when the cap came from env / discovered
        (the endpoint previously iterated only the file layer, so
        env-only and discovered-only deployments showed ``route: null``
        — codex round 2 P3 on this PR).

        Layer order matches ``get_route_context_cap`` so the route key
        attributed to the cap is the one that won precedence.
        """
        self._ensure_loaded()
        model_lower = model_id.lower()

        def _best_key(layer: Dict[str, int]) -> Optional[str]:
            best_key: Optional[str] = None
            best_len = -1
            for known_route in layer:
                key_lower = known_route.lower()
                if (
                    model_lower == key_lower
                    or model_lower.startswith(key_lower + "/")
                ) and len(key_lower) > best_len:
                    best_key = known_route
                    best_len = len(key_lower)
            return best_key

        for layer in (
            self._env_route_context_caps,
            self._discovered_route_context_caps,
            self._route_context_caps,
        ):
            matched = _best_key(layer)
            if matched is not None:
                return matched
        return None

    def get_route_context_cap(self, model_id: str) -> Optional[int]:
        """Return a route-level per-turn payload cap for ``model_id``, or None.

        Precedence (highest wins, longest-route-key wins for ties
        within a layer):

        1. ``KESTREL_*_CONTEXT_CAP`` env vars (already merged into
           ``_route_context_caps``). The operator's explicit override
           — always wins so they can force a specific value.
        2. Runtime-discovered values from upstream server responses
           (``_discovered_route_context_caps``). Ground truth for
           THIS session under THIS plan/account.
        3. ``kestrel.toml [llm.route_context_caps]`` and
           ``model_catalog.toml [route_context_caps]`` (both already
           merged into ``_route_context_caps`` by ``load()``).

        Reads exclusively from the dedicated dicts (and env overrides
        on top). The structural separation is load-bearing: Ollama
        bare model IDs share the ``word:word`` shape (e.g.
        ``llama3.2:3b``), so a character heuristic on
        ``_context_limits`` would let Ollama entries match as if they
        were route caps on a route-qualified selection like
        ``ollama:local/llama3.2:3b`` (codex round-3 P2 on PR #1396).

        Matching rule: the route key must equal the model string,
        OR the model string must start with ``"<route_key>/"``. A
        bare substring check would let ``"openai:plan"`` falsely
        cap a different route like ``"openai:plan-pro/gpt-5.5"``
        (codex round-5 P2 on PR #1396). With multiple matching
        keys, the longest wins.
        """
        self._ensure_loaded()
        model_lower = model_id.lower()

        def _best_for(layer: Dict[str, int]) -> Optional[int]:
            """Longest-route-key wins within a layer."""
            best: Optional[int] = None
            best_len = -1
            for known_route, limit in layer.items():
                key_lower = known_route.lower()
                if (
                    model_lower == key_lower
                    or model_lower.startswith(key_lower + "/")
                ) and len(key_lower) > best_len:
                    best = limit
                    best_len = len(key_lower)
            return best

        # Layer 1: env vars — operator's explicit override, always wins.
        env_cap = _best_for(self._env_route_context_caps)
        if env_cap is not None:
            return env_cap

        # Layer 2: runtime-discovered values from upstream session events.
        # Ground truth for THIS session under THIS plan.
        discovered = _best_for(self._discovered_route_context_caps)
        if discovered is not None:
            return discovered

        # Layer 3: static config (kestrel.toml + model_catalog.toml).
        return _best_for(self._route_context_caps)

    def get_model_pricing(self, model_id: str) -> Optional[CatalogPricing]:
        """The operator's ``[llm.catalog.pricing]`` entry for a model, if any.

        Matches the exact model id first, then the id without its date suffix
        (``claude-sonnet-4-5-20250929`` -> ``claude-sonnet-4-5``). Nothing
        looser: a price written for one model never prices another, so
        ``gpt-5`` does not price ``gpt-5-mini``.
        """
        self._ensure_loaded()
        for key in (model_id, _strip_date_suffix(model_id)):
            entry = self._pricing.get(key)
            if entry is not None:
                return entry
        return None

    def get_context_limit(self, model_id: str) -> Optional[int]:
        """
        Get the context limit for a model.

        Args:
            model_id: The model ID to look up

        Returns:
            Context limit in tokens, or None if not configured
        """
        self._ensure_loaded()

        # Try exact match first
        if model_id in self._context_limits:
            return self._context_limits[model_id]

        # Try base model name (before :)
        base_model = model_id.split(":")[0]
        if base_model in self._context_limits:
            return self._context_limits[base_model]

        # Partial match — prefer the LONGEST substring match so route prefixes
        # like "openai:plan" beat bare model entries like "gpt-5" when both
        # appear in a route-qualified id ("openai:plan/gpt-5.5"). Without
        # this, dict-insertion-order determines the winner — fine for the
        # original ``gpt-4`` → ``gpt-4-turbo`` case, but wrong once we
        # register a route-level per-turn cap that must take precedence
        # over the model's full context window (#1395).
        model_lower = model_id.lower()
        best_match: Optional[int] = None
        best_len = -1
        for known_model, limit in self._context_limits.items():
            key_lower = known_model.lower()
            if key_lower in model_lower and len(key_lower) > best_len:
                best_match = limit
                best_len = len(key_lower)
        return best_match

    def get_model_for_size(self, vendor: str, size: str) -> Optional[str]:
        """Look up the canonical model ID for a vendor at a size tier.

        Size tiers are vendor-relative — "large" means "the biggest
        general-purpose chat model this vendor publishes," not a fixed
        token threshold. They're config (model_catalog.toml
        [size_tiers]) so a new generation requires editing one section,
        not chasing version numbers across the codebase.

        Args:
            vendor: e.g. "anthropic", "openai", "ollama"
            size:   "small", "medium", or "large"

        Returns:
            The configured model ID, or None when the vendor or size
            tier isn't declared. Callers decide whether None is a skip
            (tests) or a fallback (production selection).
        """
        self._ensure_loaded()
        vendor_tiers = self._size_tiers.get(vendor, {})
        return vendor_tiers.get(size)

    def get_tool_support(self, model_id: str) -> Optional[bool]:
        """Get tool support override for a model.

        Returns:
            True/False if explicitly configured, None if not in catalog.
        """
        self._ensure_loaded()

        if model_id in self._tool_support:
            return self._tool_support[model_id]

        # Try base model name (before :)
        base_model = model_id.split(":")[0]
        if base_model in self._tool_support:
            return self._tool_support[base_model]

        return None

    # Deprecation keywords that, when present in a vendor's description, mark
    # the model is_deprecated. Config-driven terms would overwrite this; the
    # default covers the wording every major vendor uses.
    _DEPRECATION_KEYWORDS = (
        "deprecated",
        "legacy",
        "will be retired",
        "retired on",
        "end of life",
        "eol",
        "sunset",
    )

    def enrich_model(self, model: ModelInfo) -> ModelInfo:
        """
        Enrich a ModelInfo with catalog + heuristic signals.

        Applies (in order): hidden override, category override (including
        ``completion``), display name, context limit, tool support, deprecation
        from description.

        Featured status is OR-additive (legacy ``[featured]`` can promote but
        never demote).
        """
        self._ensure_loaded()

        # Featured: OR logic — never unfeature a model that was already featured
        if self.is_featured(model.provider, model.id):
            model.is_featured = True
        # If not in legacy featured list, preserve existing is_featured value

        # Hidden: emergency override from [hidden].
        model.is_hidden = self.is_hidden(model.provider, model.id)

        # Category resolution order (#2015):
        #   1. explicit catalog [categories] entry — highest, operator intent.
        #   2. pattern inference from the id — catches the audio/image/realtime
        #      models that OpenAI's /models API stamps as plain CHAT (it returns
        #      no category), so tts/whisper/transcribe/realtime/dall-e stop
        #      polluting the chat dropdown.
        #   3. otherwise keep the adapter-detected category (e.g. Ollama
        #      embedding, Gemini's reported category).
        catalog_category = self._get_explicit_category(model.provider, model.id)
        if catalog_category is not None:
            model.category = catalog_category
        elif model.category == ModelCategory.CHAT:
            inferred = _infer_category_from_id(model.id)
            if inferred is not None:
                model.category = inferred

        # Display name override
        override = self._display_names.get(model.id)
        if override:
            model.display_name = override

        # Context limit: catalog is a fallback for providers that don't
        # report a context window (per the [context_limits_override] section
        # header). When discovery DID return a value, trust it — provider
        # APIs are the source of truth, the catalog is the offline safety
        # net. Without this guard, stale catalog entries silently demote a
        # real 1M-window model to whatever the TOML says when the vendor
        # quietly expanded the window.
        if model.context_limit is None:
            context_limit = self.get_context_limit(model.id)
            if context_limit is not None:
                model.context_limit = context_limit

        # Tool support override
        tool_support = self.get_tool_support(model.id)
        if tool_support is not None:
            model.supports_tools = tool_support

        # Deprecation from vendor-reported description.
        if model.description:
            desc_lower = model.description.lower()
            if any(kw in desc_lower for kw in self._DEPRECATION_KEYWORDS):
                model.is_deprecated = True

        return model

    def enrich_models(
        self,
        models: List[ModelInfo],
        pinned_featured: Optional[Dict[str, Set[str]]] = None,
    ) -> List[ModelInfo]:
        """Enrich a list of models. Runs per-model enrichment, then the
        cross-model passes that need the full list: canonical-alias detection,
        then recency-based featuring + age deprecation (#2015). Order matters —
        featuring reads ``is_canonical_alias`` (to prefer aliases over dated
        snapshots) and the per-model deprecation/category already applied above.

        ``pinned_featured`` (``{vendor: {model_id}}``) are concrete models the
        caller wants kept featured as operator intent — e.g. models configured
        in ``kestrel.toml``, which may have no useful ``created_at`` and would
        otherwise fall outside the recency top-N. Merged with the legacy
        ``[featured]`` TOML set; both are re-derived each run, so featuring never
        depends on an incoming/cached ``is_featured`` flag.
        """
        self._ensure_loaded()
        enriched = [self.enrich_model(m) for m in models]
        _mark_canonical_aliases(enriched)

        explicit_featured: Dict[str, Set[str]] = {
            vendor: set(ids) for vendor, ids in self._featured.items()
        }
        for vendor, ids in (pinned_featured or {}).items():
            explicit_featured.setdefault(vendor, set()).update(ids)

        _apply_recency_visibility(
            enriched,
            featured_per_vendor=self._featured_per_vendor,
            deprecate_after_days=self._deprecate_after_days,
            explicit_featured=explicit_featured,
        )
        return enriched

    def get_featured_models(self, provider: str) -> Set[str]:
        """Get the set of featured model IDs for a provider.

        Note: This returns from the legacy [featured] section only.
        True featured status is now computed dynamically.
        """
        self._ensure_loaded()
        return self._featured.get(provider, set())

    def get_all_providers(self) -> List[str]:
        """Get list of all configured providers."""
        self._ensure_loaded()
        providers = set(self._featured.keys())
        providers.update(self._hidden.keys())
        return sorted(providers)

    # --- Discovery Cache ---

    def write_cache(self, models: List[ModelInfo]) -> None:
        """Write discovered models to cache file for fast startup.

        Args:
            models: List of enriched ModelInfo objects from discovery
        """
        try:
            from datetime import datetime, timezone
            cache_data = {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "model_count": len(models),
                "models": [m.to_dict() for m in models],
            }
            with open(self.cache_path, "w") as f:
                json.dump(cache_data, f, indent=2, default=str)
            logger.info(f"Wrote discovery cache: {len(models)} models to {self.cache_path}")
        except Exception as e:
            logger.warning(f"Failed to write discovery cache: {e}")

    def load_cache(self) -> Optional[List[ModelInfo]]:
        """Load models from discovery cache file.

        Returns:
            List of ModelInfo objects if cache exists, None otherwise
        """
        if not self.cache_path.exists():
            return None

        try:
            with open(self.cache_path, "r") as f:
                cache_data = json.load(f)

            models = [ModelInfo.from_dict(m) for m in cache_data.get("models", [])]
            generated_at = cache_data.get("generated_at", "unknown")
            logger.info(f"Loaded discovery cache: {len(models)} models (generated: {generated_at})")
            return models
        except Exception as e:
            logger.warning(f"Failed to load discovery cache: {e}")
            return None


# Global singleton instance
_catalog_service: Optional[ModelCatalogService] = None


def get_catalog_service() -> ModelCatalogService:
    """Get or create the global catalog service instance."""
    global _catalog_service
    if _catalog_service is None:
        _catalog_service = ModelCatalogService()
    return _catalog_service
