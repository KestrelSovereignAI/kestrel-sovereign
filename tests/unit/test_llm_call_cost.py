"""The canonical per-call LLM cost and every surface that reads it (#4614).

One computation (``kestrel_sovereign.llm.call_cost.compute_call_cost``)
prices a call when ``LLMService._log_llm_call`` records it; the
``a2a_llm_calls`` row stores the result; ``get_llm_stats`` and
``GET /api/observability/costs`` sum what was stored. These tests pin:

- the four bases, and that only ``provider_reported`` / ``computed`` carry
  money;
- the failure paths: missing usage, unknown price, invalid price entry,
  provider-reported and computed disagreeing (provider wins, visibly);
- that a subscription route never reports money, even when priced;
- that historical rows stay ``unpriced`` with a reason, never ``$0``;
- the aggregation on SQLite and PostgreSQL.
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from kestrel_sovereign.a2a.stores.unified.observability_store import (
    ObservabilityStore,
)
from kestrel_sovereign.endpoints.observability import (
    cost_period_window,
    router as observability_router,
)
from kestrel_sovereign.llm import model_cache
from kestrel_sovereign.llm.call_cost import (
    SUBSCRIPTION_REASON,
    UNRECORDED_COST_REASON,
    CallCost,
    CostBasis,
    PricingResolution,
    RouteBilling,
    adapter_billing,
    compute_call_cost,
    costs_disagree,
    parse_route_billing,
    resolve_model_pricing,
    route_billing,
    stored_basis,
)
from kestrel_sovereign.llm.claude_cli_adapter import ClaudeCliAdapter
from kestrel_sovereign.llm.claude_max_adapter import ClaudeMaxAdapter
from kestrel_sovereign.llm.codex_adapter import CodexAdapter
from kestrel_sovereign.llm.model_catalog import ModelCatalogService
from kestrel_sovereign.llm.model_metadata import (
    ModelInfo,
    ModelPricing,
    ModelPricingError,
)
from kestrel_sovereign.llm.openrouter_adapter import openrouter_listed_pricing
from kestrel_sovereign.llm.service import LLMService

SONNET = ModelPricing(input=3.0, output=15.0, cache_read=0.3, cache_write=3.75)
CATALOG = PricingResolution(pricing=SONNET, source="[llm.catalog.pricing] 'sonnet'")


def _cost(**overrides) -> CallCost:
    arguments = dict(
        route="anthropic:api",
        model="sonnet",
        billing=RouteBilling.METERED,
        provider_reported_usd=None,
        pricing=CATALOG,
        input_tokens=1_000,
        output_tokens=2_000,
    )
    arguments.update(overrides)
    return compute_call_cost(**arguments)


# --------------------------------------------------------------------------
# compute_call_cost: the four bases
# --------------------------------------------------------------------------


def test_computed_cost_prices_input_and_output_from_the_canonical_pricing():
    cost = _cost()
    assert cost.basis is CostBasis.COMPUTED
    # 1k input at $3/1M + 2k output at $15/1M.
    assert math.isclose(cost.amount_usd, 0.003 + 0.030)
    assert cost.computed_usd == cost.amount_usd
    assert "[llm.catalog.pricing] 'sonnet'" in cost.reason
    assert cost.disagrees is False


def test_computed_cost_prices_cache_buckets_at_their_own_rates():
    cost = _cost(cache_read_input_tokens=10_000, cache_creation_input_tokens=1_000)
    expected = (1_000 * 3.0 + 2_000 * 15.0 + 10_000 * 0.3 + 1_000 * 3.75) / 1e6
    assert cost.basis is CostBasis.COMPUTED
    assert math.isclose(cost.amount_usd, expected)


def test_cache_tokens_without_a_cache_price_are_unpriced_not_input_priced():
    pricing = PricingResolution(
        pricing=ModelPricing(input=3.0, output=15.0), source="the listing"
    )
    cost = _cost(pricing=pricing, cache_read_input_tokens=500)
    assert cost.basis is CostBasis.UNPRICED
    assert cost.amount_usd is None
    assert "no cache_read price" in cost.reason


@pytest.mark.parametrize(
    ("usage", "reason"),
    [
        (dict(usage_available=False), "reported no token usage"),
        (dict(input_tokens=None, output_tokens=None), "reported no token usage"),
        (dict(input_tokens=None), "no input token count"),
        (dict(output_tokens=None), "no output token count"),
    ],
)
def test_missing_usage_is_unpriced_with_the_reason(usage, reason):
    cost = _cost(**usage)
    assert cost.basis is CostBasis.UNPRICED
    assert cost.amount_usd is None
    assert reason in cost.reason


def test_unknown_model_price_is_unpriced_never_zero():
    cost = _cost(pricing=PricingResolution(), model="mystery-model", route="x:api")
    assert cost.basis is CostBasis.UNPRICED
    assert cost.amount_usd is None
    assert cost.to_dict()["amount_usd"] is None
    assert "no price is known for model 'mystery-model' on route 'x:api'" in cost.reason


def test_an_invalid_price_entry_is_reported_as_the_reason():
    broken = PricingResolution(
        source="[llm.catalog.pricing] 'sonnet'", error="missing price fields: output"
    )
    cost = _cost(pricing=broken)
    assert cost.basis is CostBasis.UNPRICED
    assert "is invalid: missing price fields: output" in cost.reason


def test_provider_reported_cost_matching_the_price_list():
    cost = _cost(provider_reported_usd=0.033)
    assert cost.basis is CostBasis.PROVIDER_REPORTED
    assert cost.amount_usd == 0.033
    assert cost.disagrees is False
    assert "matches the price computed from" in cost.reason


def test_provider_reported_cost_wins_and_the_disagreement_is_visible():
    cost = _cost(provider_reported_usd=0.05)
    assert cost.basis is CostBasis.PROVIDER_REPORTED
    assert cost.amount_usd == 0.05
    assert math.isclose(cost.computed_usd, 0.033)
    assert cost.disagrees is True
    assert cost.to_dict()["disagrees"] is True
    assert "differs from the price computed from" in cost.reason


def test_provider_reported_cost_without_a_price_list():
    cost = _cost(provider_reported_usd=0.01, pricing=PricingResolution())
    assert cost.basis is CostBasis.PROVIDER_REPORTED
    assert cost.amount_usd == 0.01
    assert cost.computed_usd is None
    assert cost.disagrees is False


@pytest.mark.parametrize("report", [-0.5, float("nan"), float("inf"), True, "0.01"])
def test_an_unusable_provider_report_is_not_spend(report):
    cost = _cost(provider_reported_usd=report)
    assert cost.basis is CostBasis.COMPUTED
    assert "unusable charge" in cost.reason
    unpriced = _cost(provider_reported_usd=report, pricing=PricingResolution())
    assert unpriced.basis is CostBasis.UNPRICED
    assert unpriced.amount_usd is None


def test_a_subscription_route_never_reports_money():
    cost = _cost(billing=RouteBilling.SUBSCRIPTION, provider_reported_usd=0.5)
    assert cost.basis is CostBasis.SUBSCRIPTION
    assert cost.amount_usd is None
    assert cost.reason.startswith(SUBSCRIPTION_REASON)
    # The same canonical pricing may give an estimate, labelled as one.
    assert math.isclose(cost.computed_usd, 0.033)
    assert "API-equivalent estimate" in cost.reason
    assert cost.disagrees is False


def test_a_subscription_route_without_pricing_or_usage_is_still_subscription():
    cost = _cost(
        billing=RouteBilling.SUBSCRIPTION,
        pricing=PricingResolution(),
        usage_available=False,
    )
    assert cost.basis is CostBasis.SUBSCRIPTION
    assert cost.amount_usd is None
    assert cost.computed_usd is None
    assert cost.reason == SUBSCRIPTION_REASON


# --------------------------------------------------------------------------
# CallCost invariants: the basis check
# --------------------------------------------------------------------------


@pytest.mark.parametrize("basis", [CostBasis.SUBSCRIPTION, CostBasis.UNPRICED])
def test_basis_check_refuses_money_on_a_non_spend_basis(basis):
    with pytest.raises(ValueError, match="carries no amount"):
        CallCost(amount_usd=0.0, basis=basis, reason="r")


@pytest.mark.parametrize("basis", [CostBasis.PROVIDER_REPORTED, CostBasis.COMPUTED])
@pytest.mark.parametrize("amount", [None, -1.0, float("nan")])
def test_basis_check_requires_an_amount_on_a_spend_basis(basis, amount):
    with pytest.raises(ValueError, match="needs an amount"):
        CallCost(amount_usd=amount, basis=basis, reason="r")


def test_a_cost_needs_a_reason():
    with pytest.raises(ValueError, match="reason"):
        CallCost(amount_usd=None, basis=CostBasis.UNPRICED, reason="")


def test_costs_disagree_at_one_micro_dollar():
    assert not costs_disagree(0.0331, 0.0331 + 9e-7)
    assert costs_disagree(0.0331, 0.0331 + 1.1e-6)


def test_a_stored_row_without_a_cost_reads_back_unpriced():
    cost = CallCost.from_record(
        amount_usd=None, basis=None, reason=None, computed_usd=None
    )
    assert cost.basis is CostBasis.UNPRICED
    assert cost.amount_usd is None
    assert cost.reason == UNRECORDED_COST_REASON


def test_a_stored_unknown_basis_reads_back_unpriced_and_names_it():
    assert stored_basis("bartered", "r") == (
        CostBasis.UNPRICED, "the stored cost basis 'bartered' is not known",
    )
    cost = CallCost.from_record(
        amount_usd=1.0, basis="bartered", reason="r", computed_usd=None
    )
    assert cost.basis is CostBasis.UNPRICED
    assert cost.amount_usd is None


def test_a_stored_inconsistent_cost_reads_back_unpriced():
    cost = CallCost.from_record(
        amount_usd=2.0, basis="subscription", reason="r", computed_usd=None
    )
    assert cost.basis is CostBasis.UNPRICED
    assert cost.amount_usd is None
    assert "cannot be read" in cost.reason


# --------------------------------------------------------------------------
# Pricing sources
# --------------------------------------------------------------------------


def _catalog(tmp_path, body: str) -> ModelCatalogService:
    path = tmp_path / "model_catalog.toml"
    path.write_text(body, encoding="utf-8")
    return ModelCatalogService(config_path=path)


def test_catalog_pricing_matches_exact_id_then_date_suffix_only(tmp_path):
    catalog = _catalog(
        tmp_path,
        '[pricing]\n'
        '"claude-sonnet-4-5" = { input = 3, output = 15, cache_read = 0.3 }\n'
        '"gpt-5" = { input = 1.25, output = 10.0 }\n',
    )
    exact = catalog.get_model_pricing("gpt-5")
    assert exact.key == "gpt-5"
    assert exact.pricing == ModelPricing(input=1.25, output=10.0)

    dated = catalog.get_model_pricing("claude-sonnet-4-5-20250929")
    assert dated.key == "claude-sonnet-4-5"
    assert dated.pricing.cache_read == 0.3
    assert dated.pricing.cache_write is None

    # A price written for one model never prices another.
    assert catalog.get_model_pricing("gpt-5-mini") is None


def test_an_invalid_catalog_entry_keeps_its_error(tmp_path, caplog):
    catalog = _catalog(
        tmp_path,
        '[pricing]\n'
        '"no-output" = { input = 3 }\n'
        '"negative" = { input = -1, output = 1 }\n'
        '"typo" = { input = 1, output = 1, cache_reed = 1 }\n',
    )
    with caplog.at_level(logging.ERROR):
        catalog.load()
    assert catalog.get_model_pricing("no-output").error == "missing price fields: output"
    assert "must be finite and >= 0" in catalog.get_model_pricing("negative").error
    assert "unknown price fields: cache_reed" in catalog.get_model_pricing("typo").error
    assert catalog.get_model_pricing("typo").pricing is None


def test_operator_pricing_wins_and_a_broken_entry_is_not_replaced(tmp_path):
    listed = ModelInfo(
        id="m", provider="openrouter", display_name="m",
        pricing=ModelPricing(input=1.0, output=2.0),
    )
    catalog = _catalog(tmp_path, '[pricing]\n"m" = { input = 5, output = 6 }\n')
    chosen = resolve_model_pricing("m", vendor="openrouter", catalog=catalog, discovered=[listed])
    assert chosen.pricing == ModelPricing(input=5.0, output=6.0)
    assert chosen.source == "[llm.catalog.pricing] 'm'"

    broken = _catalog(tmp_path, '[pricing]\n"m" = { input = 5 }\n')
    chosen = resolve_model_pricing("m", vendor="openrouter", catalog=broken, discovered=[listed])
    assert chosen.pricing is None
    assert chosen.error


def test_discovered_pricing_applies_only_to_the_routes_vendor(tmp_path):
    catalog = _catalog(tmp_path, "[pricing]\n")
    listed = ModelInfo(
        id="m", provider="openrouter", display_name="m",
        pricing=ModelPricing(input=1.0, output=2.0),
    )
    found = resolve_model_pricing("m", vendor="openrouter", catalog=catalog, discovered=[listed])
    assert found.pricing == ModelPricing(input=1.0, output=2.0)
    assert found.source == "the openrouter model listing"
    assert resolve_model_pricing(
        "m", vendor="anthropic", catalog=catalog, discovered=[listed]
    ) == PricingResolution()
    assert resolve_model_pricing(
        "m", vendor=None, catalog=catalog, discovered=[listed]
    ) == PricingResolution()


def test_openrouter_listing_price_is_parsed_per_million():
    price = openrouter_listed_pricing({
        "prompt": "0.000003",
        "completion": "0.000015",
        "input_cache_read": "0.0000003",
        "request": "0",
    })
    assert price == ModelPricing(input=3.0, output=15.0, cache_read=0.3, cache_write=None)
    assert openrouter_listed_pricing({"prompt": "0", "completion": "0"}) == ModelPricing(0.0, 0.0)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        {"prompt": "0.000003"},
        {"prompt": "-1", "completion": "-1"},
        {"prompt": "abc", "completion": "0.1"},
        {"prompt": "0.000003", "completion": "0.000015", "request": "0.01"},
    ],
)
def test_openrouter_listing_without_a_usable_price_is_unknown_not_zero(raw):
    assert openrouter_listed_pricing(raw) is None


def test_model_info_pricing_round_trips_and_unreadable_cache_is_unknown():
    info = ModelInfo(id="m", provider="openrouter", display_name="m", pricing=SONNET)
    assert ModelInfo.from_dict(info.to_dict()).pricing == SONNET
    stale = info.to_dict() | {"pricing": {"input": "cheap", "output": 1}}
    assert ModelInfo.from_dict(stale).pricing is None
    assert ModelInfo.from_dict(info.to_dict() | {"pricing": None}).pricing is None


def test_model_pricing_refuses_non_numbers():
    with pytest.raises(ModelPricingError):
        ModelPricing.from_mapping({"input": True, "output": 1})
    with pytest.raises(ModelPricingError):
        ModelPricing.from_mapping("3/15")


# --------------------------------------------------------------------------
# Route billing
# --------------------------------------------------------------------------


def test_plan_adapters_declare_subscription_billing():
    codex = CodexAdapter.__new__(CodexAdapter)
    cli = ClaudeCliAdapter.__new__(ClaudeCliAdapter)
    assert adapter_billing(codex) is RouteBilling.SUBSCRIPTION
    assert adapter_billing(cli) is RouteBilling.SUBSCRIPTION


def test_claude_max_is_subscription_only_with_its_oauth_login():
    oauth = ClaudeMaxAdapter.__new__(ClaudeMaxAdapter)
    oauth._oauth_token_manager = object()
    assert adapter_billing(oauth) is RouteBilling.SUBSCRIPTION
    keyed = ClaudeMaxAdapter.__new__(ClaudeMaxAdapter)
    assert adapter_billing(keyed) is RouteBilling.METERED


def test_an_adapter_that_declares_nothing_is_metered():
    assert adapter_billing(MagicMock()) is RouteBilling.METERED
    assert adapter_billing(object()) is RouteBilling.METERED


def test_route_billing_setting_overrides_the_adapter():
    codex = CodexAdapter.__new__(CodexAdapter)
    assert route_billing({"adapter": codex}) is RouteBilling.SUBSCRIPTION
    assert route_billing(
        {"adapter": codex, "billing": RouteBilling.METERED}
    ) is RouteBilling.METERED
    assert route_billing(None) is RouteBilling.METERED


def test_route_billing_setting_is_validated_at_registration():
    assert parse_route_billing("anthropic", "plan", None) is None
    assert parse_route_billing("x", "y", "subscription") is RouteBilling.SUBSCRIPTION
    with pytest.raises(ValueError, match="x:y: billing must be one of"):
        parse_route_billing("x", "y", "free")


def _ollama_route(**route_cfg):
    from kestrel_sovereign.llm.provider_registry import ProviderRegistry

    info = ProviderRegistry({})._build_route(
        "ollama", "local", {"is_cloud": False},
        {"adapter": "OllamaAdapter", "host": "http://ollama.test:11434", "model": "auto"}
        | route_cfg,
    )
    [route] = LLMService.__new__(LLMService)._convert_providers_format([info])
    return route


def test_the_registry_carries_the_route_billing_setting_to_the_service():
    assert route_billing(_ollama_route()) is RouteBilling.METERED
    assert _ollama_route()["billing"] is None
    route = _ollama_route(billing="subscription")
    assert route["billing"] is RouteBilling.SUBSCRIPTION
    assert route_billing(route) is RouteBilling.SUBSCRIPTION


def test_the_registry_refuses_a_route_with_an_unknown_billing():
    with pytest.raises(ValueError, match="ollama:local: billing must be one of"):
        _ollama_route(billing="free")


# --------------------------------------------------------------------------
# The record path: LLMService._log_llm_call -> the a2a_llm_calls row
# --------------------------------------------------------------------------


@pytest.fixture
def empty_model_cache(monkeypatch):
    """A discovery cache holding nothing, so no other test's models price calls."""
    monkeypatch.setattr(model_cache, "_shared_cache", model_cache.SharedModelCache())


@pytest.fixture
async def recorded(tmp_path, empty_model_cache):
    """An ``LLMService`` recording into a real SQLite observability store."""
    from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

    backend = SQLiteBackend(str(tmp_path / "obs.db"))
    await backend.connect()
    store = ObservabilityStore(backend)
    await store.initialize()

    service = LLMService.__new__(LLMService)
    service._observability_store = store
    service._owner_agent_did = "did:test:cost"
    service.providers = [
        {"name": "anthropic:api", "vendor": "anthropic", "adapter": MagicMock()},
        {
            "name": "openai:plan",
            "vendor": "openai",
            "adapter": CodexAdapter.__new__(CodexAdapter),
        },
    ]
    try:
        yield SimpleNamespace(service=service, store=store)
    finally:
        await store.close()


async def _log(service, **overrides):
    arguments = dict(
        provider="anthropic:api",
        model="claude-sonnet-4-5-20250929",
        duration_ms=10,
        success=True,
        input_tokens=1_000,
        output_tokens=2_000,
    )
    arguments.update(overrides)
    await service._log_llm_call(**arguments)


async def _only_call(store):
    [call] = await store.query_llm_calls(agent_did="did:test:cost")
    return call


@pytest.mark.asyncio
async def test_record_path_stores_a_computed_cost(recorded, kestrel_toml_catalog, caplog):
    kestrel_toml_catalog("pricing", {"claude-sonnet-4-5": "{ input = 3, output = 15 }"})
    with caplog.at_level(logging.INFO, logger="kestrel_sovereign.llm.service"):
        await _log(recorded.service)
    call = await _only_call(recorded.store)
    assert call.cost["basis"] == "computed"
    assert math.isclose(call.cost["amount_usd"], 0.033)
    assert "[llm.catalog.pricing] 'claude-sonnet-4-5'" in call.cost["reason"]

    [line] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("llm.usage: ")]
    usage = json.loads(line.removeprefix("llm.usage: "))
    assert usage["call_cost"]["basis"] == "computed"
    assert math.isclose(usage["call_cost"]["amount_usd"], 0.033)


@pytest.mark.asyncio
async def test_record_path_prefers_the_provider_report(recorded, kestrel_toml_catalog):
    kestrel_toml_catalog("pricing", {"claude-sonnet-4-5": "{ input = 3, output = 15 }"})
    await _log(recorded.service, cost=0.04)
    call = await _only_call(recorded.store)
    assert call.cost["basis"] == "provider_reported"
    assert call.cost["amount_usd"] == 0.04
    assert math.isclose(call.cost["computed_usd"], 0.033)
    assert call.cost["disagrees"] is True
    # The existing metadata key is unchanged.
    assert call.metadata["provider_reported_cost_usd"] == 0.04


@pytest.mark.asyncio
async def test_record_path_plan_route_never_records_money(recorded, kestrel_toml_catalog):
    kestrel_toml_catalog("pricing", {"gpt-5.5": "{ input = 1, output = 10 }"})
    await _log(recorded.service, provider="openai:plan", model="gpt-5.5", cost=0.2)
    call = await _only_call(recorded.store)
    assert call.cost["basis"] == "subscription"
    assert call.cost["amount_usd"] is None
    assert math.isclose(call.cost["computed_usd"], 0.021)


@pytest.mark.asyncio
async def test_record_path_unknown_price_is_unpriced(recorded, kestrel_toml_catalog):
    kestrel_toml_catalog("pricing", {"some-other-model": "{ input = 1, output = 1 }"})
    await _log(recorded.service)
    call = await _only_call(recorded.store)
    assert call.cost["basis"] == "unpriced"
    assert call.cost["amount_usd"] is None
    assert "no price is known for model 'claude-sonnet-4-5-20250929'" in call.cost["reason"]


@pytest.mark.asyncio
async def test_record_path_missing_usage_is_unpriced(recorded, kestrel_toml_catalog):
    kestrel_toml_catalog("pricing", {"claude-sonnet-4-5": "{ input = 3, output = 15 }"})
    await _log(
        recorded.service, input_tokens=None, output_tokens=None, usage_available=False,
    )
    call = await _only_call(recorded.store)
    assert call.cost["basis"] == "unpriced"
    assert "reported no token usage" in call.cost["reason"]


@pytest.mark.asyncio
async def test_record_path_prices_an_embedding_by_its_input(recorded, kestrel_toml_catalog):
    kestrel_toml_catalog("pricing", {"embed-1": "{ input = 0.02, output = 0 }"})
    await _log(
        recorded.service, model="embed-1", input_tokens=50_000, output_tokens=None,
        modality="embedding",
    )
    call = await _only_call(recorded.store)
    assert call.cost["basis"] == "computed"
    assert math.isclose(call.cost["amount_usd"], 0.001)


@pytest.mark.asyncio
async def test_record_path_keeps_the_record_when_pricing_fails(
    recorded, monkeypatch, caplog
):
    def broken(**_):
        raise RuntimeError("pricing exploded")

    monkeypatch.setattr(recorded.service, "_call_cost", broken)
    with caplog.at_level(logging.WARNING):
        await _log(recorded.service)
    call = await _only_call(recorded.store)
    assert call.cost["basis"] == "unpriced"
    assert call.cost["reason"] == "the cost could not be computed (RuntimeError)"
    assert "Could not price LLM call" in caplog.text


# --------------------------------------------------------------------------
# Storage and aggregation, on SQLite and PostgreSQL
# --------------------------------------------------------------------------


@pytest.fixture
def agent_dids():
    """DIDs nobody else has used: a shared PostgreSQL table keeps old rows."""
    unique = uuid4().hex[:12]
    return f"did:test:cost-mine-{unique}", f"did:test:cost-theirs-{unique}"


async def _seed(store, agent):
    """Calls covering every basis, plus a row recorded without a cost."""
    reported_agree = CallCost(
        0.010, CostBasis.PROVIDER_REPORTED, "agree", computed_usd=0.010,
    )
    reported_disagree = CallCost(
        0.020, CostBasis.PROVIDER_REPORTED, "disagree", computed_usd=0.015,
    )
    for cost in (reported_agree, reported_disagree):
        await store.log_llm_call(
            provider="openrouter:api", model="anthropic/claude", duration_ms=5,
            input_tokens=100, output_tokens=10, agent_did=agent, cost=cost,
        )
    await store.log_llm_call(
        provider="anthropic:api", model="sonnet", duration_ms=5,
        input_tokens=1_000, output_tokens=2_000, agent_did=agent,
        cost=CallCost(0.033, CostBasis.COMPUTED, "computed", computed_usd=0.033),
    )
    await store.log_llm_call(
        provider="openai:plan", model="gpt-5.5", duration_ms=5,
        input_tokens=500, output_tokens=50, agent_did=agent,
        cost=CallCost(None, CostBasis.SUBSCRIPTION, SUBSCRIPTION_REASON, computed_usd=0.7),
    )
    await store.log_llm_call(
        provider="anthropic:api", model="sonnet", duration_ms=5,
        input_tokens=None, output_tokens=None, agent_did=agent,
        cost=CallCost.unpriced("the provider reported no token usage for this call"),
    )
    # A historical row: written without a cost result.
    await store.log_llm_call(
        provider="anthropic:api", model="sonnet", duration_ms=5,
        input_tokens=10, output_tokens=10, agent_did=agent,
    )


@pytest.fixture
async def seeded_store(db_backend, agent_dids):
    store = ObservabilityStore(db_backend)
    await store.initialize()
    mine, theirs = agent_dids
    await _seed(store, mine)
    await store.log_llm_call(
        provider="anthropic:api", model="sonnet", duration_ms=5,
        input_tokens=1, output_tokens=1, agent_did=theirs,
        cost=CallCost(9.0, CostBasis.COMPUTED, "theirs"),
    )
    return store


def _row(rows, route, model):
    [row] = [r for r in rows if r["route"] == route and r["model"] == model]
    return row


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_stored_cost_reads_back_per_call(seeded_store, agent_dids):
    mine, _ = agent_dids
    calls = await seeded_store.query_llm_calls(agent_did=mine)
    by_basis = {}
    for call in calls:
        by_basis.setdefault(call.cost["basis"], []).append(call.cost)
    assert sorted(by_basis) == ["computed", "provider_reported", "subscription", "unpriced"]
    assert all(c["amount_usd"] is None for c in by_basis["subscription"])
    assert all(c["amount_usd"] is None for c in by_basis["unpriced"])
    assert UNRECORDED_COST_REASON in {c["reason"] for c in by_basis["unpriced"]}
    assert [c["disagrees"] for c in by_basis["provider_reported"]].count(True) == 1


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_cost_breakdown_per_agent_model_and_route(seeded_store, agent_dids):
    mine, _ = agent_dids
    stats = await seeded_store.get_llm_stats(agent_did=mine)
    rows = stats["cost_by_agent_model_route"]
    assert {r["agent_did"] for r in rows} == {mine}
    assert stats["total_calls"] == 6

    reported = _row(rows, "openrouter:api", "anthropic/claude")
    assert reported["calls"] == 2
    assert math.isclose(reported["spend_usd"], 0.030)
    slot = reported["by_basis"]["provider_reported"]
    assert slot["disagreeing_calls"] == 1
    assert math.isclose(slot["computed_usd"], 0.025)
    assert slot["computed_calls"] == 2

    sonnet = _row(rows, "anthropic:api", "sonnet")
    assert sonnet["calls"] == 3
    assert math.isclose(sonnet["spend_usd"], 0.033)
    assert sonnet["priced_calls"] == 1
    assert sonnet["by_basis"]["unpriced"]["calls"] == 2
    assert sonnet["by_basis"]["unpriced"]["reasons"] == {
        "the provider reported no token usage for this call": 1,
        UNRECORDED_COST_REASON: 1,
    }


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_cost_breakdown_never_counts_a_subscription_as_spend(
    seeded_store, agent_dids
):
    mine, _ = agent_dids
    stats = await seeded_store.get_llm_stats(agent_did=mine)
    plan = _row(stats["cost_by_agent_model_route"], "openai:plan", "gpt-5.5")
    assert plan["spend_usd"] is None
    assert plan["priced_calls"] == 0
    assert plan["by_basis"]["subscription"]["calls"] == 1
    assert math.isclose(plan["by_basis"]["subscription"]["estimate_usd"], 0.7)

    totals = stats["cost_totals"]
    assert math.isclose(totals["spend_usd"], 0.063)
    assert totals == totals | {
        "calls": 6, "priced_calls": 3, "subscription_calls": 1, "unpriced_calls": 2,
    }


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_cost_breakdown_with_nothing_priced_is_none_not_zero(
    db_backend, agent_dids
):
    mine, _ = agent_dids
    store = ObservabilityStore(db_backend)
    await store.initialize()
    await store.log_llm_call(
        provider="ollama:local", model="llama", duration_ms=1,
        input_tokens=5, output_tokens=5, agent_did=mine,
        cost=CallCost.unpriced("no price is known for model 'llama'"),
    )
    stats = await store.get_llm_stats(agent_did=mine)
    [row] = stats["cost_by_agent_model_route"]
    assert row["spend_usd"] is None
    assert stats["cost_totals"]["spend_usd"] is None
    empty = await store.get_llm_stats(agent_did=f"{mine}-nobody")
    assert empty["cost_by_agent_model_route"] == []
    assert empty["cost_totals"]["spend_usd"] is None


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_an_unreadable_stored_cost_aggregates_as_unpriced_never_zero(
    db_backend, agent_dids
):
    """The aggregate reads each stored cost by the per-call rule.

    A spend basis with no amount would otherwise sum as $0 and count as
    priced; a subscription row carrying money would otherwise hide it.
    """
    mine, _ = agent_dids
    store = ObservabilityStore(db_backend)
    await store.initialize()
    corrupt = [
        ("computed", None),
        ("provider_reported", None),
        ("computed", -1.0),
        ("subscription", 4.0),
    ]
    for basis, amount in corrupt:
        await db_backend.execute(
            "INSERT INTO a2a_llm_calls (id, agent_did, provider, model, duration_ms, "
            "cost_usd, cost_basis, cost_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (uuid4().hex, mine, "x:api", "m", 1, amount, basis, "hand-edited"),
        )
    stats = await store.get_llm_stats(agent_did=mine)
    [row] = stats["cost_by_agent_model_route"]
    assert row["spend_usd"] is None
    assert row["priced_calls"] == 0
    assert list(row["by_basis"]) == ["unpriced"]
    assert row["by_basis"]["unpriced"]["calls"] == 4
    assert all(
        reason.startswith("the stored cost cannot be read")
        for reason in row["by_basis"]["unpriced"]["reasons"]
    )
    assert stats["cost_totals"]["spend_usd"] is None
    assert stats["cost_totals"]["unpriced_calls"] == 4
    for call in await store.query_llm_calls(agent_did=mine):
        assert call.cost["basis"] == "unpriced"


@pytest.mark.asyncio
async def test_legacy_table_gains_cost_columns_and_old_rows_stay_unpriced(tmp_path):
    from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

    backend = SQLiteBackend(str(tmp_path / "legacy.db"))
    await backend.connect()
    await backend.execute_script("""
        CREATE TABLE a2a_llm_calls (
            id TEXT PRIMARY KEY,
            timestamp TEXT,
            agent_did TEXT,
            session_id TEXT, companion_id TEXT, user_id TEXT,
            provider TEXT NOT NULL, model TEXT NOT NULL,
            system_prompt_preview TEXT, user_prompt_preview TEXT,
            response_preview TEXT, input_tokens INTEGER, output_tokens INTEGER,
            duration_ms INTEGER NOT NULL, success INTEGER DEFAULT 1,
            error_message TEXT, tool_calls TEXT, metadata TEXT DEFAULT '{}'
        );
        INSERT INTO a2a_llm_calls
            (id, timestamp, agent_did, provider, model, duration_ms, metadata)
        VALUES ('old', '2026-01-01T00:00:00+00:00', 'did:test:legacy',
                'openrouter:api', 'm', 7, '{"provider_reported_cost_usd": 0.5}');
    """)
    store = ObservabilityStore(backend)
    try:
        await store.initialize()
        columns = {
            row[1] for row in await backend.fetch_all("PRAGMA table_info('a2a_llm_calls')")
        }
        assert {"cost_usd", "cost_basis", "cost_reason", "cost_computed_usd"} <= columns
        [old] = await store.query_llm_calls(agent_did="did:test:legacy")
        assert old.cost["basis"] == "unpriced"
        assert old.cost["amount_usd"] is None
        assert old.cost["reason"] == UNRECORDED_COST_REASON
    finally:
        await store.close()


COST_COLUMNS = ("cost_usd", "cost_basis", "cost_reason", "cost_computed_usd")


async def _llm_call_columns(backend) -> set[str]:
    if backend.backend_type == "sqlite":
        rows = await backend.fetch_all("SELECT name FROM pragma_table_info('a2a_llm_calls')")
    else:
        rows = await backend.fetch_all(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = 'a2a_llm_calls'"
        )
    return {row[0] for row in rows}


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_core_7_database_gains_the_cost_columns_at_startup(
    native_a2a_backend_factory,
):
    """Startup skips the CORE initializers at the stored revision (#4002).

    The cost columns therefore ship with CORE revision 8, and a stored
    revision 7 is upgraded in place: without that, an existing agent
    database would never receive them and every call record would fail.
    """
    from kestrel_sovereign.a2a.native_schema import NativeStoreSchema
    from kestrel_sovereign.a2a.scope import NativeRecipientScope
    from tests.utils.native_a2a import manager_for

    scope = NativeRecipientScope("did:recipient")
    backend = native_a2a_backend_factory()
    await backend.connect()
    manager = manager_for(backend, scope, owns_backend=False)
    try:
        await manager.initialize()
        for column in COST_COLUMNS:
            await backend.execute(f"ALTER TABLE a2a_llm_calls DROP COLUMN {column}")
        await backend.execute(
            "UPDATE a2a_native_store_schema SET revision = 7 WHERE component = 'core'"
        )
        await backend.execute(
            "INSERT INTO a2a_llm_calls (id, agent_did, provider, model, duration_ms) "
            "VALUES ('old', 'did:recipient', 'anthropic:api', 'sonnet', 3)"
        )
    finally:
        await manager.close()
        await backend.close()

    backend = native_a2a_backend_factory()
    await backend.connect()
    manager = manager_for(backend, scope, owns_backend=False)
    try:
        assert not await _llm_call_columns(backend) & set(COST_COLUMNS)
        await manager.initialize()
        assert await _llm_call_columns(backend) >= set(COST_COLUMNS)
        [(_, revision)] = await backend.fetch_all(
            "SELECT component, revision FROM a2a_native_store_schema WHERE component = 'core'"
        )
        assert revision == NativeStoreSchema.CORE.value[1] == 8

        store = manager.observability_store
        await store.log_llm_call(
            provider="anthropic:api", model="sonnet", duration_ms=1,
            input_tokens=1, output_tokens=1, agent_did="did:recipient",
            cost=CallCost(0.5, CostBasis.COMPUTED, "new"),
        )
        calls = {c.event_id: c for c in await store.query_llm_calls(agent_did="did:recipient")}
        assert calls["old"].cost["basis"] == "unpriced"
        assert calls["old"].cost["reason"] == UNRECORDED_COST_REASON
        [new] = [c for key, c in calls.items() if key != "old"]
        assert new.cost["amount_usd"] == 0.5
    finally:
        await manager.close()
        await backend.close()


# --------------------------------------------------------------------------
# GET /api/observability/costs
# --------------------------------------------------------------------------


def test_cost_period_windows_are_utc_calendar_periods():
    now = datetime(2026, 12, 26, 15, 30, tzinfo=timezone.utc)  # a Saturday
    assert cost_period_window("day", now) == (
        datetime(2026, 12, 26, tzinfo=timezone.utc), now,
    )
    assert cost_period_window("week", now) == (
        datetime(2026, 12, 21, tzinfo=timezone.utc), now,
    )
    assert cost_period_window("month", now) == (
        datetime(2026, 12, 1, tzinfo=timezone.utc), now,
    )
    with pytest.raises(ValueError):
        cost_period_window("year", now)


def _client(store, agent_did: str) -> httpx.AsyncClient:
    """In-loop ASGI client, so the PostgreSQL pool stays on this loop."""
    app = FastAPI()
    app.include_router(observability_router)
    app.state.agent = SimpleNamespace(
        observability_store=store, did=agent_did, agent_name="display-name",
    )
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    )


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_costs_endpoint_reports_the_routed_agents_week(seeded_store, agent_dids):
    mine, theirs = agent_dids
    async with _client(seeded_store, mine) as client:
        response = await client.get("/api/observability/costs?period=week")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["period"] == "week"
    assert body["agent_did"] == mine
    assert {row["agent_did"] for row in body["rows"]} == {mine}
    assert math.isclose(body["totals"]["spend_usd"], 0.063)
    plan = _row(body["rows"], "openai:plan", "gpt-5.5")
    assert plan["spend_usd"] is None

    async with _client(seeded_store, theirs) as client:
        body = (await client.get("/api/observability/costs?period=day")).json()
    assert math.isclose(body["totals"]["spend_usd"], 9.0)


@pytest.mark.asyncio
async def test_costs_endpoint_refuses_an_unknown_period(tmp_path):
    async with _client(MagicMock(), "did:test:x") as client:
        response = await client.get("/api/observability/costs?period=year")
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_costs_endpoint_without_a_store_is_unavailable():
    async with _client(None, "did:test:x") as client:
        response = await client.get("/api/observability/costs")
    assert response.status_code == 503


@pytest.mark.asyncio
async def test_costs_endpoint_reads_only_this_period(db_backend, agent_dids):
    mine, _ = agent_dids
    store = ObservabilityStore(db_backend)
    await store.initialize()
    await store.log_llm_call(
        provider="anthropic:api", model="sonnet", duration_ms=1,
        input_tokens=1, output_tokens=1, agent_did=mine,
        cost=CallCost(1.0, CostBasis.COMPUTED, "now"),
    )
    long_ago = datetime.now(timezone.utc) - timedelta(days=60)
    await db_backend.execute(
        "UPDATE a2a_llm_calls SET timestamp = ? WHERE agent_did = ?",
        (store.to_timestamp_param(long_ago), mine),
    )
    async with _client(store, mine) as client:
        body = (await client.get("/api/observability/costs?period=month")).json()
    assert body["rows"] == []
    assert body["totals"]["spend_usd"] is None
