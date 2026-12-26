"""The canonical cost of one LLM call (#4614).

One function, :func:`compute_call_cost`, turns what is known about a call into
a :class:`CallCost`. ``LLMService._log_llm_call`` runs it once, when the call
is recorded, and the ``a2a_llm_calls`` row stores the result. Every surface
that shows what a model cost (the ``llm.usage`` line, the observability
aggregates, ``/api/observability/costs``, the console) reads that stored
result; none computes a cost of its own.

A cost has exactly one basis:

``provider_reported``
    The provider said what it charged (OpenRouter ``usage.cost``). It wins
    over any price list. When a price list also prices the call, that figure
    is kept as ``computed_usd`` so a disagreement stays visible.
``computed``
    No provider report; the canonical pricing (:func:`resolve_model_pricing`)
    priced the reported token usage.
``subscription``
    The route is billed by subscription (``anthropic:plan``, ``openai:plan``).
    Such a call never reports money: ``amount_usd`` is always ``None``.
    ``computed_usd`` may carry an API-equivalent *estimate* from the same
    canonical pricing; it is labelled as one and is never spend.
``unpriced``
    Nothing priced the call. ``reason`` says why. An unpriced call is never
    reported as ``$0``.

Pricing comes from the operator's ``[llm.catalog.pricing]`` table, else from
the price a provider's model listing reports. Adapters' family-level
``cost_per_1m_tokens`` defaults are deliberately not used: they are
conservative routing hints, not the price of a specific model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, Iterable, Mapping, Optional

from .model_metadata import TOKENS_PER_PRICE_UNIT, ModelPricing

if TYPE_CHECKING:
    from .model_catalog import ModelCatalogService
    from .model_metadata import ModelInfo

#: Two USD amounts that differ by at least this much disagree. One
#: micro-dollar: below it, a difference is float rounding, not a price.
#: The observability aggregate compares stored amounts with the same value.
COST_DISAGREEMENT_USD = 1e-6

#: The reason a stored call that carries no cost result reads back with.
UNRECORDED_COST_REASON = (
    "no cost was recorded with this call (recorded before per-call cost tracking)"
)

#: The reason every subscription-billed call carries.
SUBSCRIPTION_REASON = "plan (subscription): billed by subscription, not per call"


class CostBasis(str, Enum):
    """Where a call's cost figure came from."""

    PROVIDER_REPORTED = "provider_reported"
    COMPUTED = "computed"
    SUBSCRIPTION = "subscription"
    UNPRICED = "unpriced"


#: The bases whose ``amount_usd`` is money that was spent.
SPEND_BASES = frozenset({CostBasis.PROVIDER_REPORTED, CostBasis.COMPUTED})


class RouteBilling(str, Enum):
    """How a route is billed: per call, or by a subscription."""

    METERED = "metered"
    SUBSCRIPTION = "subscription"


def costs_disagree(first: float, second: float) -> bool:
    """Whether two USD amounts differ by at least one micro-dollar."""
    return abs(first - second) >= COST_DISAGREEMENT_USD


def _valid_amount(value: Any) -> Optional[float]:
    """A USD amount as a float, or ``None`` when it is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    amount = float(value)
    if not math.isfinite(amount) or amount < 0:
        return None
    return amount


def stored_basis(basis: Any, reason: Any) -> tuple[CostBasis, str]:
    """Read a stored ``cost_basis``/``cost_reason`` pair.

    A row without a basis was recorded without a cost result and stays
    ``unpriced`` with :data:`UNRECORDED_COST_REASON`; a basis this code does
    not know is ``unpriced`` too, naming it. Neither ever reads as money.
    """
    if basis is None:
        return CostBasis.UNPRICED, UNRECORDED_COST_REASON
    try:
        known = CostBasis(basis)
    except ValueError:
        return CostBasis.UNPRICED, f"the stored cost basis {basis!r} is not known"
    return known, str(reason or "")


@dataclass(frozen=True)
class CallCost:
    """The cost of one LLM call: ``{amount_usd | None, basis, reason}``.

    ``amount_usd`` is money spent, and only a ``provider_reported`` or
    ``computed`` cost carries it. ``computed_usd`` is what the canonical
    pricing says the call costs: the amount itself for ``computed``, the
    cross-check for ``provider_reported``, and the API-equivalent estimate
    for ``subscription``.
    """

    amount_usd: Optional[float]
    basis: CostBasis
    reason: str
    computed_usd: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.basis, CostBasis):
            raise ValueError(f"unknown cost basis {self.basis!r}")
        if not self.reason:
            raise ValueError("a call cost needs a reason")
        if self.basis in SPEND_BASES:
            if _valid_amount(self.amount_usd) is None:
                raise ValueError(
                    f"a {self.basis.value} cost needs an amount, got {self.amount_usd!r}"
                )
        elif self.amount_usd is not None:
            raise ValueError(
                f"a {self.basis.value} cost carries no amount, got {self.amount_usd!r}"
            )
        if self.computed_usd is not None and _valid_amount(self.computed_usd) is None:
            raise ValueError(f"invalid computed cost {self.computed_usd!r}")

    @property
    def disagrees(self) -> bool:
        """A provider-reported charge that the canonical pricing does not match."""
        return (
            self.basis is CostBasis.PROVIDER_REPORTED
            and self.amount_usd is not None
            and self.computed_usd is not None
            and costs_disagree(self.amount_usd, self.computed_usd)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "amount_usd": self.amount_usd,
            "basis": self.basis.value,
            "reason": self.reason,
            "computed_usd": self.computed_usd,
            "disagrees": self.disagrees,
        }

    @classmethod
    def unpriced(cls, reason: str) -> "CallCost":
        return cls(amount_usd=None, basis=CostBasis.UNPRICED, reason=reason)

    @classmethod
    def from_record(
        cls,
        *,
        amount_usd: Any,
        basis: Any,
        reason: Any,
        computed_usd: Any,
    ) -> "CallCost":
        """Read a stored cost back. A row without one stays ``unpriced``."""
        known, known_reason = stored_basis(basis, reason)
        if known is CostBasis.UNPRICED and basis != CostBasis.UNPRICED.value:
            return cls.unpriced(known_reason)
        try:
            return cls(
                amount_usd=None if amount_usd is None else float(amount_usd),
                basis=known,
                reason=known_reason,
                computed_usd=None if computed_usd is None else float(computed_usd),
            )
        except (TypeError, ValueError) as error:
            return cls.unpriced(f"the stored cost cannot be read: {error}")


@dataclass(frozen=True)
class PricingResolution:
    """The canonical price for one model, and where it came from.

    ``error`` names an operator price entry that exists but is invalid. It is
    reported as the reason the call is unpriced rather than silently replaced
    by another source.
    """

    pricing: Optional[ModelPricing] = None
    source: Optional[str] = None
    error: Optional[str] = None


def resolve_model_pricing(
    model: str,
    *,
    vendor: Optional[str],
    catalog: "ModelCatalogService",
    discovered: Iterable["ModelInfo"],
) -> PricingResolution:
    """The one place a model's price is looked up.

    The operator's ``[llm.catalog.pricing]`` entry wins (exact model id,
    then the id without its date suffix). Otherwise the price the vendor's
    model listing reported, when discovery carried one. Otherwise none.
    """
    configured = catalog.get_model_pricing(model)
    if configured is not None:
        return PricingResolution(
            pricing=configured.pricing,
            source=f"[llm.catalog.pricing] '{configured.key}'",
            error=configured.error,
        )
    if vendor:
        for info in discovered:
            if (
                getattr(info, "provider", None) == vendor
                and getattr(info, "id", None) == model
                and getattr(info, "pricing", None) is not None
            ):
                return PricingResolution(
                    pricing=info.pricing, source=f"the {vendor} model listing"
                )
    return PricingResolution()


def adapter_billing(adapter: Any) -> RouteBilling:
    """How an adapter's route is billed, as the adapter declares it.

    An adapter class declares a subscription route by defining
    ``billing_mode()``. The method is looked up on the class, so an adapter
    that does not define it (an external plugin, a test double) is metered.
    """
    declare = getattr(type(adapter), "billing_mode", None)
    if declare is None:
        return RouteBilling.METERED
    declared = declare(adapter)
    if not isinstance(declared, str):
        raise TypeError(
            f"{type(adapter).__name__}.billing_mode() returned {declared!r}"
        )
    return RouteBilling(declared)


def parse_route_billing(vendor: str, route: str, value: Any) -> Optional[RouteBilling]:
    """Validate a route's ``billing`` setting; ``None`` when it is not set."""
    if value is None:
        return None
    try:
        return RouteBilling(value)
    except ValueError:
        allowed = ", ".join(repr(mode.value) for mode in RouteBilling)
        raise ValueError(
            f"Route {vendor}:{route}: billing must be one of {allowed}, got {value!r}"
        ) from None


def route_billing(route: Optional[Mapping[str, Any]]) -> RouteBilling:
    """A route's billing: its ``billing`` setting, else its adapter's declaration.

    A call on a name that is no configured route (a leased inference route) is
    metered.
    """
    if not route:
        return RouteBilling.METERED
    configured = route.get("billing")
    if configured is not None:
        return RouteBilling(configured)
    return adapter_billing(route.get("adapter"))


def _list_price(
    *,
    route: str,
    model: str,
    pricing: PricingResolution,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    cache_creation_input_tokens: Optional[int],
    cache_read_input_tokens: Optional[int],
    usage_available: bool,
) -> tuple[Optional[float], str]:
    """The call priced from the canonical pricing, or ``None`` and why not."""
    if not usage_available or (input_tokens is None and output_tokens is None):
        return None, "the provider reported no token usage for this call"
    if input_tokens is None:
        return None, "the provider reported no input token count for this call"
    if output_tokens is None:
        return None, "the provider reported no output token count for this call"
    if pricing.error is not None:
        return None, f"the price entry {pricing.source} is invalid: {pricing.error}"
    if pricing.pricing is None:
        return None, f"no price is known for model '{model}' on route '{route}'"
    price = pricing.pricing
    buckets = (
        (input_tokens, price.input, "input"),
        (output_tokens, price.output, "output"),
        (cache_read_input_tokens, price.cache_read, "cache_read"),
        (cache_creation_input_tokens, price.cache_write, "cache_write"),
    )
    total = 0.0
    for tokens, rate, name in buckets:
        if not tokens:
            continue
        if tokens < 0:
            return None, f"the provider reported a negative {name} token count"
        if rate is None:
            return None, f"{pricing.source} has no {name} price for model '{model}'"
        total += tokens * rate
    return total / TOKENS_PER_PRICE_UNIT, f"computed from {pricing.source}"


def compute_call_cost(
    *,
    route: str,
    model: str,
    billing: RouteBilling,
    provider_reported_usd: Any,
    pricing: PricingResolution,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    cache_creation_input_tokens: Optional[int] = None,
    cache_read_input_tokens: Optional[int] = None,
    usage_available: bool = True,
) -> CallCost:
    """The canonical cost of one call. See the module docstring for the bases.

    ``input_tokens`` follows the SDK's cache-aware contract: it excludes the
    separately reported cache buckets, which are priced at their own rates.
    """
    list_price, list_note = _list_price(
        route=route,
        model=model,
        pricing=pricing,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_input_tokens=cache_creation_input_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        usage_available=usage_available,
    )

    if billing is RouteBilling.SUBSCRIPTION:
        reason = SUBSCRIPTION_REASON
        if list_price is not None:
            reason += f"; computed_usd is an API-equivalent estimate {list_note}"
        return CallCost(
            amount_usd=None,
            basis=CostBasis.SUBSCRIPTION,
            reason=reason,
            computed_usd=list_price,
        )

    reported = _valid_amount(provider_reported_usd)
    if reported is not None:
        if list_price is None:
            reason = "charge reported by the provider"
        elif costs_disagree(reported, list_price):
            reason = (
                "charge reported by the provider; it differs from the price "
                f"{list_note}"
            )
        else:
            reason = f"charge reported by the provider; it matches the price {list_note}"
        return CallCost(
            amount_usd=reported,
            basis=CostBasis.PROVIDER_REPORTED,
            reason=reason,
            computed_usd=list_price,
        )

    invalid_report = (
        ""
        if provider_reported_usd is None
        else f"; the provider reported an unusable charge {provider_reported_usd!r}"
    )
    if list_price is not None:
        return CallCost(
            amount_usd=list_price,
            basis=CostBasis.COMPUTED,
            reason=list_note + invalid_report,
            computed_usd=list_price,
        )
    return CallCost.unpriced(list_note + invalid_report)


__all__ = [
    "COST_DISAGREEMENT_USD",
    "SPEND_BASES",
    "SUBSCRIPTION_REASON",
    "UNRECORDED_COST_REASON",
    "CallCost",
    "CostBasis",
    "PricingResolution",
    "RouteBilling",
    "adapter_billing",
    "compute_call_cost",
    "costs_disagree",
    "parse_route_billing",
    "resolve_model_pricing",
    "route_billing",
    "stored_basis",
]
