"""Route-scoped model catalogs (#2262).

A vendor's routes expose different serveable model sets — ``openai:plan``
(codex) serves the codex set, ``openai:api`` the full platform catalog. These
tests pin:

* per-route model lists differ and don't cross-contaminate (a plan route's list
  excludes api-only models when the route advertises its own set),
* ``ModelInfo.underlying_provider`` is populated for OpenRouter ids and
  round-trips through ``to_dict``/``from_dict``.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from kestrel_sovereign.llm.model_cache import get_shared_model_cache
from kestrel_sovereign.llm.model_discovery import ModelDiscoveryMixin
from kestrel_sovereign.llm.model_metadata import ModelCategory, ModelInfo


@pytest.fixture(autouse=True)
def _clear_shared_cache():
    get_shared_model_cache().clear()
    yield
    get_shared_model_cache().clear()


def _chat(model_id: str, provider: str = "openai") -> ModelInfo:
    return ModelInfo(
        id=model_id,
        provider=provider,
        display_name=model_id,
        category=ModelCategory.CHAT,
    )


@pytest.mark.asyncio
async def test_claude_plan_auto_attempt_refreshes_a_changed_default(monkeypatch):
    """An old model can remain available after the subscription default changes."""
    from kestrel_sovereign.llm.claude_cli_adapter import ClaudeCliAdapter
    from tests.utils.process_local_llm_service import process_local_service

    initial_model, next_model = "claude-sonnet-4-6", "claude-opus-4-6"
    default_model = initial_model

    @asynccontextmanager
    async def cli_session(*args, **kwargs):
        yield object(), {"models": [
            {"value": "default", "resolvedModel": default_model},
            {"value": initial_model},
            {"value": next_model},
        ]}

    adapter = ClaudeCliAdapter()
    monkeypatch.setattr(adapter, "_client", cli_session)
    route = {"name": "anthropic:plan", "vendor": "anthropic", "model": "auto",
             "adapter": adapter, "client": None}
    service = process_local_service([route])
    first_attempt = await service._resolve_prompt_attempt(route, "auto", False)
    assert first_attempt.model == initial_model

    default_model = next_model
    next_attempt = await service._resolve_prompt_attempt(route, "auto", False)
    assert next_attempt.model == next_model


@pytest.mark.asyncio
async def test_claude_plan_catalog_does_not_treat_an_unresolved_latest_alias_as_a_pin(monkeypatch):
    from kestrel_sovereign.llm.claude_cli_adapter import ClaudeCliAdapter

    model, alias = "claude-sonnet-4-6", "claude-sonnet-4-6-latest"

    @asynccontextmanager
    async def cli_session(*args, **kwargs):
        yield object(), {"models": [{"value": model}, {"value": alias}]}

    adapter = ClaudeCliAdapter()
    monkeypatch.setattr(adapter, "_client", cli_session)
    models = await adapter.list_models()

    assert {item.id for item in models} == {model}
    assert adapter.resolve_catalog_model(alias) is None


class _Svc(ModelDiscoveryMixin):
    """Minimal harness exposing only what ``discover_models_for_route`` needs."""

    def __init__(self, vendor_models, route_catalogs):
        self.providers = []
        self._vendor_models = list(vendor_models)
        self._route_catalogs = dict(route_catalogs)

    async def discover_all_models(self, *, use_cache=True, featured_only=False,
                                  category=None, providers=None, include_scoped_routes=True):
        # Stand in for the real discovery: return the vendor set filtered the
        # same way the real method would, and leave ``_route_catalogs`` as
        # pre-seeded by the test.
        return self._filter_models(
            list(self._vendor_models),
            featured_only=featured_only,
            category=category,
            providers=providers,
        )


@pytest.mark.asyncio
async def test_plan_route_list_excludes_api_only_models():
    """A route-scoped (plan) list must come from THAT route's catalog and never
    inherit api-only models from the vendor's broader discovery (#2262)."""
    vendor_models = [_chat("gpt-5.5"), _chat("gpt-5.5-pro")]  # full api catalog
    route_catalogs = {"openai:plan": [_chat("gpt-5.5")]}      # codex serves less
    svc = _Svc(vendor_models, route_catalogs)

    plan = await svc.discover_models_for_route("openai", "plan")
    api = await svc.discover_models_for_route("openai", "api")

    plan_ids = {m.id for m in plan}
    api_ids = {m.id for m in api}

    assert plan_ids == {"gpt-5.5"}
    assert "gpt-5.5-pro" in api_ids
    # The two routes of the same vendor do NOT return the same set.
    assert plan_ids != api_ids
    # No api-only model leaked into the plan list.
    assert "gpt-5.5-pro" not in plan_ids


@pytest.mark.asyncio
async def test_route_without_own_catalog_inherits_vendor_set():
    """A route with no route-specific catalog falls back to the vendor set."""
    vendor_models = [_chat("gpt-5.5"), _chat("gpt-5.5-pro")]
    svc = _Svc(vendor_models, route_catalogs={})

    api = await svc.discover_models_for_route("openai", "api")

    assert {m.id for m in api} == {"gpt-5.5", "gpt-5.5-pro"}


@pytest.mark.asyncio
async def test_empty_route_catalog_does_not_leak_vendor_models():
    """An empty route-specific catalog means the route advertises no explicit
    set — it must NOT fall through to the vendor's api-only membership."""
    vendor_models = [_chat("gpt-5.5"), _chat("gpt-5.5-pro")]
    svc = _Svc(vendor_models, route_catalogs={"openai:plan": []})

    plan = await svc.discover_models_for_route("openai", "plan")

    assert plan == []


@pytest.mark.asyncio
async def test_plan_only_discovery_cannot_seed_another_services_api_catalog(tmp_path, monkeypatch):
    from kestrel_sovereign.llm import model_catalog
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from tests.utils.process_local_llm_service import process_local_service

    monkeypatch.setattr(
        model_catalog, "_catalog_service",
        model_catalog.ModelCatalogService(cache_path=tmp_path / "models.json"),
    )
    plan_adapter = CodexAdapter()
    plan_adapter.list_models = AsyncMock(return_value=[_chat("plan-only")])
    plan = process_local_service([{
        "name": "openai:plan", "vendor": "openai", "route": "plan",
        "model": "auto", "adapter": plan_adapter, "client": None,
    }])
    plan.reconcile_embedding_capabilities = AsyncMock()
    plan.reconcile_decision_capabilities = AsyncMock()
    assert [model.id for model in await plan.discover_all_models(use_cache=False)] == ["plan-only"]
    assert all(model.id != "plan-only" for model in get_shared_model_cache().get_any() or [])

    api_adapter = MagicMock()
    api_adapter.list_models = AsyncMock(return_value=[_chat("api-only")])
    api = process_local_service([{
        "name": "openai:api", "vendor": "openai", "route": "api",
        "model": "auto", "adapter": api_adapter, "client": object(),
    }])
    api.reconcile_embedding_capabilities = AsyncMock()
    api.reconcile_decision_capabilities = AsyncMock()
    assert [model.id for model in await api.discover_models_for_route("openai", "api")] == ["api-only"]
    api_adapter.list_models.assert_awaited_once()
    assert api.providers[0]["model"] == "api-only"

    # A subsequent plan-only refresh must preserve the API publication and
    # its age as well as its model IDs.
    api_snapshot = get_shared_model_cache().snapshot()
    api_cache = (tmp_path / "models.json").read_bytes()
    await plan.discover_all_models(use_cache=False)
    assert get_shared_model_cache().snapshot() is api_snapshot
    assert (tmp_path / "models.json").read_bytes() == api_cache


@pytest.mark.asyncio
async def test_plan_only_general_catalog_applies_catalog_visibility(tmp_path, monkeypatch):
    from kestrel_sovereign.llm import model_catalog
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from tests.utils.process_local_llm_service import process_local_service

    config = tmp_path / "catalog.toml"
    config.write_text('[hidden]\nopenai = ["plan-hidden"]\n[featured]\nopenai = ["plan-visible"]\n')
    monkeypatch.setattr(
        model_catalog, "_catalog_service",
        model_catalog.ModelCatalogService(config_path=config, cache_path=tmp_path / "models.json"),
    )
    adapter = CodexAdapter()
    adapter.list_models = AsyncMock(return_value=[_chat("plan-hidden"), _chat("plan-visible")])
    svc = process_local_service([{
        "name": "openai:plan", "vendor": "openai", "route": "plan",
        "model": "auto", "adapter": adapter, "client": None,
    }])
    svc.reconcile_embedding_capabilities = AsyncMock()
    svc.reconcile_decision_capabilities = AsyncMock()
    for use_cache in (False, True):
        models = await svc.discover_all_models(use_cache=use_cache, featured_only=True)
        assert [model.id for model in models] == ["plan-visible"]
    assert [model.id for model in await svc.discover_all_models()] == ["plan-visible"]


@pytest.mark.asyncio
async def test_general_plan_listing_refreshes_its_expired_catalog_even_with_a_warm_shared_cache(monkeypatch):
    from kestrel_sovereign.llm import codex_adapter
    from kestrel_sovereign.llm.model_cache import DEFAULT_CACHE_TTL_SECONDS
    from tests.utils.process_local_llm_service import process_local_service

    adapter = codex_adapter.CodexAdapter()
    now = 1000.0
    advertised_model = "original-plan-model"
    requests = []

    async def request(method, _params, *, timeout):
        if method == "model/list":
            requests.append(advertised_model)
            return {"data": [{"model": advertised_model}]}
        assert method == "config/read"
        return {"config": {}, "origins": {}, "layers": []}

    monkeypatch.setattr(codex_adapter, "time", SimpleNamespace(monotonic=lambda: now), raising=False)
    adapter._client = SimpleNamespace(ensure_started=AsyncMock(), request=request)
    service = process_local_service([{
        "name": "openai:plan", "vendor": "openai", "route": "plan", "model": "auto", "adapter": adapter,
    }])
    service.reconcile_embedding_capabilities = AsyncMock()
    service.reconcile_decision_capabilities = AsyncMock()
    get_shared_model_cache().set([_chat("api-only")])

    assert [model.id for model in await service.discover_all_models()] == ["original-plan-model"]
    advertised_model = "new-plan-model"
    now += DEFAULT_CACHE_TTL_SECONDS - 1
    assert [model.id for model in await service.discover_all_models()] == ["original-plan-model"]
    now += 1
    assert [model.id for model in await service.discover_all_models()] == ["new-plan-model"]
    assert requests == ["original-plan-model", "new-plan-model"]


@pytest.mark.asyncio
async def test_cold_plan_listing_excludes_shared_api_rows_while_refreshing(monkeypatch):
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from tests.utils.process_local_llm_service import process_local_service

    cache = get_shared_model_cache()
    cache.set([_chat("api-only")], covered_vendors=frozenset({"openai"}))
    plan = CodexAdapter()
    plan.list_models = AsyncMock(return_value=[_chat("plan-live")])
    service = process_local_service([
        {"name": "openai:plan", "vendor": "openai", "route": "plan", "model": "auto", "adapter": plan},
        {"name": "anthropic:api", "vendor": "anthropic", "route": "api", "model": "auto", "adapter": MagicMock()},
    ])
    schedule_refresh = MagicMock()
    monkeypatch.setattr(cache, "refresh_in_background", schedule_refresh)

    assert [row.id for row in await service.discover_all_models(stale_while_revalidate=True)] == ["plan-live"]
    plan.list_models.assert_awaited_once()
    schedule_refresh.assert_called_once()
    assert [row.id for row in cache.get_any()] == ["api-only"]


@pytest.mark.asyncio
async def test_alternating_partial_refreshes_preserve_each_vendors_expiration(tmp_path, monkeypatch):
    from kestrel_sovereign.llm import model_cache, model_catalog
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from tests.utils.process_local_llm_service import process_local_service

    now = 100_000_000.0
    monkeypatch.setattr(model_cache, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setattr(
        model_catalog, "_catalog_service",
        model_catalog.ModelCatalogService(config_path=tmp_path / "catalog.toml", cache_path=tmp_path / "models.json"),
    )

    def service_for(vendor):
        service = process_local_service([
            {"name": "openai:plan", "vendor": "openai", "route": "plan", "model": "auto", "adapter": CodexAdapter()},
            {"name": f"{vendor}:api", "vendor": vendor, "route": "api", "model": "auto", "adapter": MagicMock()},
        ])
        service._discover_for_vendor_route = AsyncMock(return_value=[_chat(f"{vendor}-chat", vendor)])
        service.reconcile_embedding_capabilities = AsyncMock()
        service.reconcile_decision_capabilities = AsyncMock()
        return service

    a = service_for("anthropic")
    b = service_for("google")
    step = get_shared_model_cache()._ttl / 4
    await a.discover_all_models(include_scoped_routes=False)
    now += 2 * step
    await b.discover_all_models(include_scoped_routes=False)
    now += step
    for service in (a, b):
        await service.discover_all_models(include_scoped_routes=False)
        service._discover_for_vendor_route.assert_awaited_once()

    now += 2 * step
    await a.discover_all_models(include_scoped_routes=False)
    await b.discover_all_models(include_scoped_routes=False)
    assert a._discover_for_vendor_route.await_count == 2
    b._discover_for_vendor_route.assert_awaited_once()


@pytest.mark.asyncio
async def test_bare_plan_model_override_uses_route_qualified_budget():
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from tests.utils.process_local_llm_service import process_local_service

    service = process_local_service([{
        "name": "openai:plan", "vendor": "openai", "route": "plan", "model": "auto", "adapter": CodexAdapter(),
    }])
    service.discover_models_for_route = AsyncMock()
    assert await service.prepare_turn_context_model("gpt-6.2-sol") == ("openai:plan/gpt-6.2-sol", None)
    service.discover_models_for_route.assert_not_awaited()


@pytest.mark.asyncio
async def test_automatic_openai_route_uses_its_configured_adapter():
    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
    from tests.utils.process_local_llm_service import process_local_service

    service = process_local_service([{
        "name": "openai:plan", "vendor": "openai", "route": "plan", "model": "auto",
        "adapter": MagicMock(spec=OpenAIAdapter),
    }])
    service.discover_models_for_route = AsyncMock()

    assert await service.prepare_turn_context_model(None) == (None, None)
    service.discover_models_for_route.assert_not_awaited()


@pytest.mark.asyncio
async def test_disabled_service_does_not_prepare_a_plan_turn():
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from tests.utils.process_local_llm_service import process_local_service

    service = process_local_service([{
        "name": "openai:plan", "vendor": "openai", "route": "plan", "model": "auto", "adapter": CodexAdapter(),
    }])
    service.discover_models_for_route = AsyncMock()
    service.disabled = True

    assert await service.prepare_turn_context_model(None) == (None, None)
    service.discover_models_for_route.assert_not_awaited()


def test_existing_token_counter_uses_the_current_route_catalog(tmp_path, monkeypatch):
    from kestrel_sovereign.agent.token_counter import TokenCounter
    from kestrel_sovereign.llm import model_catalog

    monkeypatch.delenv("KESTREL_OPENAI_PLAN_CONTEXT_CAP", raising=False)
    config = tmp_path / "catalog.toml"
    old_catalog = model_catalog.ModelCatalogService(config_path=config)
    old_catalog.set_discovered_route_context_cap("openai:plan", 200_000)
    monkeypatch.setattr(model_catalog, "_catalog_service", old_catalog)
    counter = TokenCounter("openai:plan/gpt-5.5")
    assert counter.resolved_context_limit() == 200_000

    current_catalog = model_catalog.ModelCatalogService(config_path=config)
    current_catalog.set_discovered_route_context_cap("openai:plan", 4096)
    monkeypatch.setattr(model_catalog, "_catalog_service", current_catalog)
    assert counter.resolved_context_limit() == 4096


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [None, "openai", "openai:plan", "openai:plan/auto"])
async def test_plan_auto_exposes_live_model_for_budgeting_without_pinning_it(tmp_path, monkeypatch, override):
    from kestrel_sovereign.agent.context_manager import ContextManager, ContextResult
    from kestrel_sovereign.agent import token_counter
    from kestrel_sovereign.llm import model_catalog
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from tests.utils.process_local_llm_service import process_local_service

    config = tmp_path / "catalog.toml"
    config.write_text("[context_limits_override]\nplan-window-test = 128000\n")
    catalog = model_catalog.ModelCatalogService(config_path=config, cache_path=tmp_path / "models.json")
    monkeypatch.setattr(model_catalog, "_catalog_service", catalog)
    adapter = CodexAdapter()
    configured = "plan-window-test"

    async def request(method, params, *, timeout):
        if method == "config/read":
            return {"config": {"model": configured}, "origins": {}, "layers": []}
        return {"data": [
            {"model": "unconfigured-default", "isDefault": True},
            {"model": "plan-window-test"},
            {"model": "later-plan"},
        ]}
    adapter._client = MagicMock(ensure_started=AsyncMock(), request=request)
    svc = process_local_service([{
        "name": "openai:plan", "vendor": "openai", "route": "plan",
        "model": "auto", "adapter": adapter, "client": None,
    }])
    manager = ContextManager.__new__(ContextManager)
    manager._llm_service = svc

    async def plan(**_kwargs):
        assert manager.model == f"openai:plan/{configured}"

    manager.build_context_plan = AsyncMock(side_effect=plan)
    manager._commit_and_render_plan = AsyncMock(side_effect=lambda _: ContextResult("", [], 0, {}))
    assert manager.model == "openai:plan/auto"
    first_turn = await manager.build_context(
        query="hi", constitution="test", prepare_turn_model=True, model_override=override,
    )
    active = svc.get_active_model_selection()
    assert active["is_auto"] and active["model"] == "openai:plan/plan-window-test"
    assert token_counter.TokenCounter(active["model"]).get_context_limit() == 128000
    assert svc.providers[0]["model"] == "auto"
    assert svc.get_active_model_id() == "plan-window-test"
    configured = "later-plan"
    next_turn = await manager.build_context(
        query="hi", constitution="test", prepare_turn_model=True, model_override=override,
    )
    assert next_turn.budgeted_plan_model == "later-plan"
    assert svc.get_active_model_id() == "later-plan"
    assert svc._resolve_concrete_model(
        None, svc.providers[0], budgeted_plan_model=first_turn.budgeted_plan_model,
    ) == "plan-window-test"


@pytest.mark.asyncio
async def test_local_turn_override_budgets_for_ollama_without_contacting_plan():
    from kestrel_sovereign.agent.context_manager import ContextManager, ContextResult
    from tests.utils.process_local_llm_service import process_local_service

    service = process_local_service([
        {"name": "openai:plan", "vendor": "openai", "route": "plan", "model": "auto"},
        {"name": "ollama:local", "vendor": "ollama", "route": "local", "model": "local-model"},
    ])
    service.discover_models_for_route = AsyncMock()
    manager = ContextManager.__new__(ContextManager)
    manager._llm_service = service

    async def plan(**_kwargs):
        assert manager.model == "ollama/local-model"

    manager.build_context_plan = AsyncMock(side_effect=plan)
    manager._commit_and_render_plan = AsyncMock(return_value=ContextResult("", [], 0, {}))
    context = await manager.build_context(
        query="hi", constitution="test", prepare_turn_model=True, model_override="local-model",
    )

    assert context.budget_model == "ollama/local-model"
    assert context.budgeted_plan_model is None
    service.discover_models_for_route.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("api_has_models", [False, True])
async def test_warm_api_catalog_does_not_start_cold_plan_discovery(api_has_models):
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.llm.model_cache import VendorDiscoveryOutcome
    from tests.utils.process_local_llm_service import process_local_service

    api_rows = [_chat("api-ready")] if api_has_models else []
    get_shared_model_cache().set(api_rows, outcomes={"openai": VendorDiscoveryOutcome.ok()})
    api = MagicMock()
    api.list_models = AsyncMock(return_value=api_rows)
    plan = CodexAdapter()
    plan.list_models = AsyncMock(return_value=[_chat("plan-only")])
    svc = process_local_service([
        {"name": "openai:api", "vendor": "openai", "route": "api",
         "model": "auto", "adapter": api, "client": object()},
        {"name": "openai:plan", "vendor": "openai", "route": "plan",
         "model": "auto", "adapter": plan, "client": None},
    ])
    svc.reconcile_embedding_capabilities = AsyncMock()
    svc.reconcile_decision_capabilities = AsyncMock()
    assert [m.id for m in await svc.discover_models_for_route("openai", "api")] == [
        m.id for m in api_rows
    ]
    plan.list_models.assert_not_awaited()
    api.list_models.assert_not_awaited()
    assert [m.id for m in await svc.discover_all_models()] == [m.id for m in api_rows]
    plan.list_models.assert_not_awaited()
    svc.providers[0]["model"] = "auto"
    await svc._ensure_models_discovered()
    plan.list_models.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("retained_before_read", [False, True])
async def test_scoped_plan_listing_honors_shared_discovery_control(retained_before_read):
    from kestrel_sovereign.execution_custody import ExecutionAuthorityError
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from tests.utils.override_writers import as_operator
    from tests.utils.process_local_llm_service import process_local_service

    cache = get_shared_model_cache()
    control = ExecutionAuthorityError("shared refresh authority revoked")
    adapter = CodexAdapter()
    app = MagicMock(request=AsyncMock(return_value={"data": [{"model": "plan"}]}))

    async def list_models():
        await adapter._refresh_codex_models(app)
        cache._refresh_error = control
        return [_chat("plan")]

    adapter.list_models = AsyncMock(side_effect=list_models)
    svc = process_local_service([{
        "name": "openai:plan", "vendor": "openai", "route": "plan",
        "model": "auto", "adapter": adapter, "client": None,
    }])
    if retained_before_read:
        cache._refresh_error = control
    try:
        with pytest.raises(ExecutionAuthorityError, match="shared refresh authority revoked"):
            await svc.discover_models_for_route("openai", "plan")
        with as_operator(), pytest.raises(ExecutionAuthorityError, match="shared refresh authority revoked"):
            svc.set_model_preference("plan", vendor="openai", route="plan")
    finally:
        cache._refresh_error = None
    assert adapter.list_models.await_count == (0 if retained_before_read else 1)
    assert not (getattr(svc, "_route_catalogs", None) or {}).get("openai:plan")
    assert svc.get_model_preference().get("model") is None
    with as_operator(), pytest.raises(ValueError, match="before its live Codex catalog is loaded"):
        svc.set_model_preference("plan", vendor="openai", route="plan")


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_vendor", ["openai", "anthropic"])
async def test_partial_plan_refresh_does_not_rejuvenate_stale_api_rows(tmp_path, monkeypatch, stale_vendor):
    from kestrel_sovereign.llm import model_catalog
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from tests.utils.process_local_llm_service import process_local_service

    monkeypatch.setattr(
        model_catalog, "_catalog_service",
        model_catalog.ModelCatalogService(cache_path=tmp_path / "models.json"),
    )
    get_shared_model_cache().set_stale([_chat("stale-api", stale_vendor)])
    plan = CodexAdapter()
    plan.list_models = AsyncMock(return_value=[_chat("plan-only")])
    other = MagicMock()
    other.list_models = AsyncMock(return_value=[_chat("other-current", "other")])
    partial = process_local_service([
        {"name": "openai:plan", "vendor": "openai", "route": "plan",
         "model": "auto", "adapter": plan, "client": None},
        {"name": "other:api", "vendor": "other", "route": "api",
         "model": "auto", "adapter": other, "client": object()},
    ])
    partial.reconcile_embedding_capabilities = AsyncMock()
    partial.reconcile_decision_capabilities = AsyncMock()
    await partial.discover_all_models(use_cache=False)
    assert "stale-api" in {m.id for m in get_shared_model_cache().get_any()}
    assert "stale-api" not in {m.id for m in model_catalog.get_catalog_service().load_cache()}

    api = MagicMock()
    api.list_models = AsyncMock(return_value=[_chat("api-current", stale_vendor)])
    svc = process_local_service([{
        "name": f"{stale_vendor}:api", "vendor": stale_vendor, "route": "api",
        "model": "auto", "adapter": api, "client": object(),
    }])
    svc.reconcile_embedding_capabilities = AsyncMock()
    svc.reconcile_decision_capabilities = AsyncMock()
    svc._load_from_disk_cache()
    assert svc.providers[0]["model"] == "auto"
    assert [m.id for m in await svc.discover_models_for_route(stale_vendor, "api")] == ["api-current"]
    assert svc.get_active_model_id() == "api-current"


@pytest.mark.asyncio
async def test_warm_plan_listing_uses_latest_verified_adapter_catalog():
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from tests.utils.process_local_llm_service import process_local_service

    adapter = CodexAdapter()
    app = MagicMock(request=AsyncMock(return_value={"data": [{"model": "latest-plan"}]}))
    await adapter._refresh_codex_models(app)
    svc = process_local_service([{
        "name": "openai:plan", "vendor": "openai", "route": "plan",
        "model": "auto", "adapter": adapter, "client": None,
    }])
    svc.reconcile_embedding_capabilities = AsyncMock()
    svc.reconcile_decision_capabilities = AsyncMock()
    svc._route_catalogs = {"openai:plan": [_chat("stale-plan")]}
    get_shared_model_cache().set([_chat("other-vendor", "other")])
    models = await svc.discover_all_models(providers=["openai"])
    assert [m.id for m in models] == ["latest-plan"]


@pytest.mark.asyncio
async def test_explicit_model_lookup_finds_a_model_on_an_automatic_plan_route():
    from kestrel_sovereign.llm.adapter import LLMResponse
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from tests.utils.override_writers import as_operator
    from tests.utils.process_local_llm_service import process_local_service

    adapter = CodexAdapter()
    app = MagicMock(request=AsyncMock(return_value={"data": [{"model": "plan-model"}]}))
    await adapter._refresh_codex_models(app)
    adapter.get_response = AsyncMock(return_value=LLMResponse(content="ok"))
    svc = process_local_service([{
        "name": "openai:plan", "vendor": "openai", "route": "plan",
        "model": "auto", "adapter": adapter, "client": None,
    }])
    with as_operator():
        result = await svc.get_response_with_model("plan-model", "system", "hello", auto_pull=False)
    assert result.content == "ok"
    assert adapter.get_response.await_args.kwargs["model"] == "plan-model"
    assert svc.providers[0]["model"] == "auto"


class TestUnderlyingProvider:
    def test_openrouter_populates_underlying_provider(self):
        m = ModelInfo(
            id="anthropic/claude-3-opus",
            provider="openrouter",
            display_name="Claude 3 Opus",
            underlying_provider="anthropic",
        )
        assert m.underlying_provider == "anthropic"

    def test_underlying_provider_round_trips(self):
        m = ModelInfo(
            id="anthropic/claude-3-opus",
            provider="openrouter",
            display_name="Claude 3 Opus",
            underlying_provider="anthropic",
        )
        data = m.to_dict()
        assert data["underlying_provider"] == "anthropic"
        restored = ModelInfo.from_dict(data)
        assert restored.underlying_provider == "anthropic"

    def test_underlying_provider_defaults_none(self):
        m = ModelInfo(id="gpt-5.5", provider="openai", display_name="GPT-5.5")
        assert m.underlying_provider is None
        assert ModelInfo.from_dict(m.to_dict()).underlying_provider is None


@pytest.mark.asyncio
async def test_openrouter_adapter_sets_underlying_provider():
    """OpenRouterAdapter.list_models must carry the id-prefix substrate onto
    each ModelInfo instead of dropping it (#2262)."""
    from kestrel_sovereign.llm.openrouter_adapter import OpenRouterAdapter

    adapter = OpenRouterAdapter()
    adapter.api_key = "test-key"

    payload = {
        "data": [
            {"id": "anthropic/claude-3-opus", "name": "Claude 3 Opus"},
            {"id": "openai/gpt-5.5", "name": "GPT-5.5"},
            {"id": "bare-model", "name": "Bare"},
        ]
    }
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json = MagicMock(return_value=payload)

    http_client = AsyncMock()
    http_client.get = AsyncMock(return_value=resp)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=http_client)
    cm.__aexit__ = AsyncMock(return_value=False)

    import kestrel_sovereign.llm.openrouter_adapter as mod
    orig = mod.httpx.AsyncClient
    mod.httpx.AsyncClient = MagicMock(return_value=cm)
    try:
        models = await adapter.list_models()
    finally:
        mod.httpx.AsyncClient = orig

    by_id = {m.id: m for m in models}
    assert by_id["anthropic/claude-3-opus"].underlying_provider == "anthropic"
    assert by_id["openai/gpt-5.5"].underlying_provider == "openai"
    # No slash → no meta-provider prefix to carry.
    assert by_id["bare-model"].underlying_provider is None
