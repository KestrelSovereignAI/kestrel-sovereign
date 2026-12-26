"""Re-exports of model metadata types from the SDK.

The canonical definitions of :class:`ModelInfo` and
:class:`ModelCategory` live in :mod:`kestrel_sdk.llm.model_info`
(promoted to the SDK in 0.5.0 alongside :class:`LLMAdapter`) so
third-party LLM provider plugins can depend only on
``kestrel-sovereign-sdk`` without pulling in the framework.

This module preserves the historical import path
``kestrel_sovereign.llm.model_metadata`` for in-tree callers and
external consumers that imported from here pre-0.5.0. New code
should prefer ``from kestrel_sdk.llm import ModelInfo, ModelCategory``.

Behavioral note for callers constructing :class:`ModelInfo`
directly: the SDK's ``ModelInfo`` defaults ``supports_streaming``
to ``False`` (conservative, matching ``supports_vision`` and
``supports_tools``). Adapters that produce ``ModelInfo`` for
streaming-capable models must set ``supports_streaming=True``
explicitly. ``ModelInfo.from_dict`` preserves the legacy
"streaming when key absent" assumption for serialized catalogs
written before the field existed.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from kestrel_sdk.llm import ModelCategory
from kestrel_sdk.llm import ModelInfo as _SDKModelInfo


#: The token count a :class:`ModelPricing` rate is quoted per.
TOKENS_PER_PRICE_UNIT = 1_000_000


class ModelPricingError(ValueError):
    """A price entry that cannot be read as a price."""


def _rate(value: Any, field_name: str) -> float:
    """One USD-per-1M-token rate: a finite number, zero or more."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelPricingError(f"{field_name} must be a number, got {value!r}")
    rate = float(value)
    if not math.isfinite(rate) or rate < 0:
        raise ModelPricingError(f"{field_name} must be finite and >= 0, got {value!r}")
    return rate


@dataclass(frozen=True)
class ModelPricing:
    """What a model charges, in USD per one million tokens (#4614).

    ``input`` and ``output`` are required: a price without both is not a
    price. ``cache_read`` and ``cache_write`` price the separately reported
    cache buckets (the SDK's cache-aware usage contract keeps them out of
    ``input_tokens``); ``None`` means the price for that bucket is unknown,
    never that it is free.

    Pricing comes from exactly two places, resolved by
    :func:`kestrel_sovereign.llm.call_cost.resolve_model_pricing`: the
    operator's ``[llm.catalog.pricing]`` table, or the price a provider's
    model listing reports (OpenRouter ``/models``). There is no built-in
    price list.
    """

    input: float
    output: float
    cache_read: Optional[float] = None
    cache_write: Optional[float] = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ModelPricing":
        """Read a price entry, refusing anything that is not a price."""
        if not isinstance(data, Mapping):
            raise ModelPricingError(f"a price entry must be a table, got {data!r}")
        unknown = sorted(set(data) - {"input", "output", "cache_read", "cache_write"})
        if unknown:
            raise ModelPricingError(f"unknown price fields: {', '.join(unknown)}")
        missing = [name for name in ("input", "output") if data.get(name) is None]
        if missing:
            raise ModelPricingError(f"missing price fields: {', '.join(missing)}")
        return cls(
            input=_rate(data["input"], "input"),
            output=_rate(data["output"], "output"),
            cache_read=(
                None if data.get("cache_read") is None
                else _rate(data["cache_read"], "cache_read")
            ),
            cache_write=(
                None if data.get("cache_write") is None
                else _rate(data["cache_write"], "cache_write")
            ),
        )

    def to_dict(self) -> Dict[str, Optional[float]]:
        return {
            "input": self.input,
            "output": self.output,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
        }


@dataclass
class ModelInfo(_SDKModelInfo):
    """Framework ModelInfo — the SDK dataclass plus ``underlying_provider``.

    Meta-provider catalogs (OpenRouter, and any future aggregator) route to
    many upstream vendors, so a single ``provider="openrouter"`` bucket hides
    the real substrate. OpenRouter's ``/models`` ids already encode it as a
    prefix (``anthropic/claude-3-opus`` → ``anthropic``); this field carries
    that prefix so UI faceting doesn't have to re-parse the id (#2262).

    The canonical shape still lives in the SDK; this subclass only ADDS the
    optional field (never reshapes existing ones) so external adapters that
    construct the SDK ``ModelInfo`` remain forward-compatible: model discovery
    lifts their records into this type, with ``underlying_provider`` at
    ``None`` (#3270). All in-tree code imports ``ModelInfo`` from this module,
    so it uniformly gets the extended type.
    """

    underlying_provider: Optional[str] = None

    #: The largest ``max_tokens`` the provider accepts for this model — its
    #: output ceiling, as the provider itself reports it (Anthropic's Models
    #: API ``max_tokens``). ``None`` when the provider does not say. It sits
    #: beside ``context_limit`` (the input window) because the two are the
    #: same kind of fact, and lives on this framework subclass, like
    #: ``underlying_provider``, until the SDK dataclass carries it (#3300).
    output_limit: Optional[int] = None

    #: The price the provider's model listing reports for this model, when it
    #: reports one (OpenRouter ``/models``). ``None`` when the listing carries
    #: no price: an unknown price, never a zero one (#4614, #2814).
    pricing: Optional[ModelPricing] = None

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data["underlying_provider"] = self.underlying_provider
        data["output_limit"] = self.output_limit
        data["pricing"] = self.pricing.to_dict() if self.pricing else None
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelInfo":
        # Reuse the SDK round-trip for the shared fields, then layer the
        # framework-only fields on top. ``super().from_dict`` returns a
        # ``cls`` instance (classmethod), so the base fields land correctly
        # and only the fields this subclass adds need to be applied here.
        model = super().from_dict(data)
        model.underlying_provider = data.get("underlying_provider")
        model.output_limit = data.get("output_limit")
        pricing = data.get("pricing")
        try:
            model.pricing = ModelPricing.from_mapping(pricing) if pricing else None
        except ModelPricingError:
            # A cached price that no longer reads as one is an unknown price.
            model.pricing = None
        return model


__all__ = [
    "TOKENS_PER_PRICE_UNIT",
    "ModelCategory",
    "ModelInfo",
    "ModelPricing",
    "ModelPricingError",
]
