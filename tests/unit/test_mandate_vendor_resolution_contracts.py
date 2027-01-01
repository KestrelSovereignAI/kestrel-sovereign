"""Contract tests for mandate vendor auto-resolution.

These guard against the *broadcast cascade* bug: if an agent calls
``set_model_preference`` with just a bare model id (no vendor), the mandate
used to persist as ``{vendor: None, model: "<id>", route: None}``. The next
request would then attempt that bare id across every configured provider in
priority order — anthropic → openai → openrouter — eventually landing on
whichever backend happened to serve something with a matching id (in one
observed case, OpenRouter serving a Gemini model for ``gpt-5-mini``). The
mandate must name a vendor; if the caller omitted one, we resolve it from
the discovery catalog or refuse.

Regression for issue observed in host.log at
2026-04-23T14:58+ (see epic #688).
"""

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from kestrel_sovereign.llm.model_metadata import ModelCategory, ModelInfo
from kestrel_sovereign.llm.service import LLMService
from tests.utils.override_writers import as_operator

# A bare service has no initialized route and no declared chain, so it admits
# no override the agent writes (#2652). The cases that must install a mandate
# on one name the operator as its writer; what they resolve is unchanged.


def _cached(models):
    """Return a mock SharedModelCache whose ``get_any()`` yields ``models``."""
    cache = MagicMock()
    cache.get_any = MagicMock(return_value=models)
    return cache


def _make_service():
    """Build a bare LLMService instance wired up enough for set/get preference."""
    svc = LLMService.__new__(LLMService)
    svc.providers = []
    svc._mandate_preference = {"vendor": None, "model": None, "route": None}
    svc._preference_persistence_callback = None
    svc._preference_persistence_tasks = set()
    return svc


def _mk_model(id_, vendor):
    return ModelInfo(
        id=id_,
        provider=vendor,
        display_name=id_,
        category=ModelCategory.CHAT,
        supports_tools=True,
    )


class TestBareModelResolution:
    """set_model_preference(model, vendor=None) auto-resolves from discovery."""

    def test_unambiguous_bare_model_auto_resolves_vendor(self):
        svc = _make_service()
        cache = _cached([_mk_model("claude-opus-4-7", "anthropic")])
        with patch(
            "kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache
        ), as_operator():
            svc.set_model_preference("claude-opus-4-7")

        pref = svc.get_model_preference()
        assert pref["vendor"] == "anthropic"
        assert pref["model"] == "claude-opus-4-7"
        assert pref["route"] is None

    @pytest.mark.asyncio
    async def test_bare_plan_model_uses_the_service_local_live_catalog(self):
        from unittest.mock import AsyncMock
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter

        svc = _make_service()
        adapter = CodexAdapter()
        app = MagicMock(request=AsyncMock(return_value={"data": [{"model": "plan-only"}]}))
        await adapter._refresh_codex_models(app)
        plan = _route("openai:plan", "openai", "plan")
        plan.update(adapter=adapter, model="auto")
        svc.providers = [plan]
        cache = _cached([_mk_model("api-only", "openai")])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache), as_operator():
            svc.set_model_preference("plan-only")
            assert svc.get_model_preference() == {"vendor": "openai", "model": "plan-only", "route": None}
            assert svc._model_available_for_route(plan, "plan-only")
            assert svc._model_available_for_route(plan, "model-added-after-discovery")
            assert svc._scoped_catalog_model_ids(plan) == {"plan-only"}
            with pytest.raises(ValueError, match="catalog has no match"):
                svc.set_model_preference("api-only")

    def test_plan_auto_resolution_ignores_lookup_order_of_scoped_catalogs(self):
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter

        svc = _make_service()
        svc._route_catalogs = {}
        plan = _route("openai:plan", "openai", "plan", model="auto")
        plan["adapter"] = CodexAdapter()
        svc.providers = [plan]
        with patch(
            "kestrel_sovereign.llm.model_selection.resolve_provider_default",
            side_effect=AssertionError("Codex auto is resolved by the app-server"),
        ):
            assert svc._resolve_concrete_model(None, plan) == "auto"

    def test_bare_model_pin_honors_the_requested_route(self):
        svc = _make_service()
        svc.providers = [
            _route("openai:plan", "openai", "plan"),
            _route("openai:api", "openai", "api"),
        ]
        svc._route_catalogs = {"openai:plan": [_mk_model("plan-only", "openai")]}
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=_cached([])):
            with pytest.raises(ValueError, match="catalog has no match"):
                svc.set_model_preference("plan-only", route="api")
            svc.set_model_preference("plan-only", route="plan")
        assert svc.get_model_preference() == {"vendor": "openai", "model": "plan-only", "route": "plan"}

    def test_ambiguous_bare_model_refuses_with_vendor_list(self):
        """A model id served by >1 vendor (e.g. openrouter mirrors) must refuse."""
        svc = _make_service()
        cache = _cached([
            _mk_model("gpt-5-mini", "openai"),
            _mk_model("gpt-5-mini", "openrouter"),
        ])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            with pytest.raises(ValueError) as exc:
                svc.set_model_preference("gpt-5-mini")

        # Error must name the ambiguous vendors so the caller can choose.
        msg = str(exc.value)
        assert "gpt-5-mini" in msg
        assert "openai" in msg
        assert "openrouter" in msg

        # Mandate was NOT persisted (the key invariant — no broadcast state
        # gets left behind on a refusal).
        assert svc.get_model_preference() == {"vendor": None, "model": None, "route": None}

    def test_unknown_bare_model_refuses(self):
        """A model not in discovery must refuse — this was the LLM-hallucinated-id path."""
        svc = _make_service()
        cache = _cached([_mk_model("claude-opus-4-7", "anthropic")])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            with pytest.raises(ValueError) as exc:
                # Hypothetical: LLM tool call with a hallucinated id.
                svc.set_model_preference("gpt-9000-ultramax")

        assert "gpt-9000-ultramax" in str(exc.value)
        assert svc.get_model_preference() == {"vendor": None, "model": None, "route": None}

    def test_empty_catalog_refuses_bare_model(self):
        """Pre-discovery / empty cache: refuse rather than silently broadcast."""
        svc = _make_service()
        cache = _cached(None)
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            with pytest.raises(ValueError):
                svc.set_model_preference("claude-opus-4-7")

        assert svc.get_model_preference() == {"vendor": None, "model": None, "route": None}

    def test_explicit_vendor_bypasses_resolution(self):
        """When caller supplies a vendor, we trust it — no catalog lookup."""
        svc = _make_service()
        cache = _cached([])  # Empty catalog would refuse a bare call.
        with patch(
            "kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache
        ), as_operator():
            svc.set_model_preference("claude-opus-4-7", vendor="anthropic", route="plan")

        pref = svc.get_model_preference()
        assert pref == {
            "vendor": "anthropic",
            "model": "claude-opus-4-7",
            "route": "plan",
        }

    def test_auto_string_still_ignored(self):
        """``auto`` short-circuits before resolution (means default routing)."""
        svc = _make_service()
        cache = _cached([])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            svc.set_model_preference("auto")  # no-op, no exception

        assert svc.get_model_preference() == {"vendor": None, "model": None, "route": None}


class TestBroadcastBugRegression:
    """The exact path that produced the "answered as Gemini" bug in host.log."""

    def test_llm_tool_call_with_bare_model_refuses_rather_than_broadcast(self):
        """Replay the LLM tool-call sequence that caused the live failure.

        Host log sequence (2026-04-23T14:58):
          1. mandate = anthropic:plan/claude-opus-4-20250514  (correct)
          2. agent streams; the response includes a tool call to set_model
             with a bare model id
          3. mandate got silently rewritten to {vendor: None, model:
             "gpt-5-mini"}
          4. next request broadcasts: anthropic:plan → openai:plan →
             openrouter:api — OpenRouter served it, agent reported "gemini"

        After this fix, step 3 raises ValueError and step 2 never succeeds in
        overwriting the mandate. The mandate stays anthropic:plan/claude-opus.
        """
        svc = _make_service()
        svc._mandate_preference = {
            "vendor": "anthropic",
            "model": "claude-opus-4-20250514",
            "route": "plan",
        }
        cache = _cached([_mk_model("claude-opus-4-20250514", "anthropic")])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            with pytest.raises(ValueError):
                svc.set_model_preference("gpt-5-mini")

        # Mandate is untouched.
        assert svc.get_model_preference() == {
            "vendor": "anthropic",
            "model": "claude-opus-4-20250514",
            "route": "plan",
        }


def _route(name, vendor, route, model="auto"):
    """A minimal configured-route dict (matches LLMService.providers shape)."""
    return {"name": name, "vendor": vendor, "route": route, "model": model}


class TestExplicitMandateValidation:
    """set_model_preference(model, vendor=..., route=...) must validate the triple.

    Symmetric guard for the explicit-vendor path. The vendor-LESS path already
    refuses unknown models; previously the explicit path persisted ANY triple
    with no catalog/route check, so a hallucinated ``{vendor, route, model}``
    landed a broken mandate that only surfaced on the next request — the same
    silent route-fidelity skew as #1927 (surfaced by the #1925 sweep, #1946).
    """

    def test_unknown_route_refuses(self):
        """An explicit vendor:route that isn't a configured route must refuse."""
        svc = _make_service()
        svc.providers = [_route("openai:api", "openai", "api")]
        cache = _cached([_mk_model("gpt-5-mini", "openai")])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            with pytest.raises(ValueError) as exc:
                svc.set_model_preference("gpt-5-mini", vendor="openai", route="plan")
        assert "openai:plan" in str(exc.value)
        # Broken mandate must NOT land.
        assert svc.get_model_preference() == {"vendor": None, "model": None, "route": None}

    def test_unknown_vendor_refuses(self):
        """An explicit vendor with no configured route must refuse."""
        svc = _make_service()
        svc.providers = [_route("openai:api", "openai", "api")]
        cache = _cached([_mk_model("gpt-5-mini", "openai")])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            with pytest.raises(ValueError):
                svc.set_model_preference("some-model", vendor="madeupvendor")
        assert svc.get_model_preference() == {"vendor": None, "model": None, "route": None}

    def test_unknown_model_on_known_route_refuses(self):
        """A real vendor/route but a model the vendor doesn't serve must refuse."""
        svc = _make_service()
        svc.providers = [_route("openai:api", "openai", "api")]
        cache = _cached([_mk_model("gpt-5-mini", "openai")])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            with pytest.raises(ValueError) as exc:
                svc.set_model_preference("gpt-5-hallucinated", vendor="openai", route="api")
        # Helpful message lists what IS available + points at list_models.
        msg = str(exc.value)
        assert "gpt-5-mini" in msg
        assert "list_models" in msg
        assert svc.get_model_preference() == {"vendor": None, "model": None, "route": None}

    def test_valid_explicit_triple_succeeds(self):
        """A real vendor/route/model in discovery persists as-is."""
        svc = _make_service()
        svc.providers = [_route("openai:api", "openai", "api")]
        cache = _cached([_mk_model("gpt-5-mini", "openai")])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            svc.set_model_preference("gpt-5-mini", vendor="openai", route="api")
        assert svc.get_model_preference() == {
            "vendor": "openai", "model": "gpt-5-mini", "route": "api",
        }

    def test_valid_vendor_only_triple_succeeds(self):
        """Vendor without route resolves against any route for that vendor."""
        svc = _make_service()
        svc.providers = [_route("openai:api", "openai", "api")]
        cache = _cached([_mk_model("gpt-5-mini", "openai")])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            svc.set_model_preference("gpt-5-mini", vendor="openai")
        assert svc.get_model_preference() == {
            "vendor": "openai", "model": "gpt-5-mini", "route": None,
        }

    def test_route_configured_default_model_always_serveable(self):
        """The route's own configured model passes even if not in the catalog."""
        svc = _make_service()
        svc.providers = [_route("openai:api", "openai", "api", model="gpt-5-configured")]
        cache = _cached([_mk_model("gpt-5-mini", "openai")])  # configured model absent
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            svc.set_model_preference("gpt-5-configured", vendor="openai", route="api")
        assert svc.get_model_preference()["model"] == "gpt-5-configured"

    def test_cold_plan_catalog_refuses_even_its_configured_default(self):
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter

        svc = _make_service()
        plan = _route("openai:plan", "openai", "plan", model="stale-plan")
        plan["adapter"] = CodexAdapter()
        svc.providers = [plan]
        svc._route_catalogs = {"openai:plan": []}
        with pytest.raises(ValueError, match="before its live Codex catalog is loaded"):
            svc.set_model_preference("stale-plan", vendor="openai", route="plan")
        assert svc.get_model_preference()["model"] is None

    def test_route_scoped_catalog_enforced(self):
        """A route with its OWN catalog (e.g. codex/openai:plan) must serve from it."""
        svc = _make_service()
        svc.providers = [_route("openai:plan", "openai", "plan")]
        # Route-scoped catalog serves only gpt-5-codex; the broader vendor
        # catalog has gpt-5-pro, which the plan route must NOT accept.
        svc._route_catalogs = {"openai:plan": [_mk_model("gpt-5-codex", "openai")]}
        cache = _cached([
            _mk_model("gpt-5-codex", "openai"),
            _mk_model("gpt-5-pro", "openai"),
        ])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            # In-catalog model succeeds.
            svc.set_model_preference("gpt-5-codex", vendor="openai", route="plan")
            assert svc.get_model_preference()["model"] == "gpt-5-codex"
            # Vendor-catalog-only model is rejected on the route-scoped route.
            with pytest.raises(ValueError):
                svc.set_model_preference("gpt-5-pro", vendor="openai", route="plan")

    def test_empty_route_catalog_refuses_plan_pin_until_discovery(self):
        """The plan route needs live evidence before persisting a model pin."""
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter

        svc = _make_service()
        plan = _route("openai:plan", "openai", "plan")
        plan["adapter"] = CodexAdapter()
        svc.providers = [plan]
        svc._route_catalogs = {"openai:plan": []}  # not yet built
        cache = _cached([_mk_model("gpt-5-codex", "openai")])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            with pytest.raises(ValueError, match="live Codex catalog"):
                svc.set_model_preference("gpt-5-anything", vendor="openai", route="plan")
        assert svc.get_model_preference()["model"] is None

    @pytest.mark.asyncio
    async def test_configured_non_codex_plan_adapter_does_not_require_codex_discovery(self):
        from unittest.mock import AsyncMock
        from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter

        svc = _make_service()
        plan = _route("openai:plan", "openai", "plan", model="configured-model")
        plan["adapter"] = OpenAIAdapter()
        svc.providers = [plan]
        svc.discover_models_for_route = AsyncMock()
        await svc.prepare_plan_pin("configured-model", "openai", "plan")
        svc.set_model_preference("configured-model", vendor="openai", route="plan")
        assert svc.get_model_preference()["model"] == "configured-model"
        svc.discover_models_for_route.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "vendor,route,api_serves_model",
        [("openai", None, False), ("openai", None, True), (None, "plan", False)],
    )
    async def test_cold_plan_pin_refreshes_only_when_it_needs_plan(self, vendor, route, api_serves_model):
        from unittest.mock import AsyncMock
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter

        svc = _make_service()
        adapter = CodexAdapter()
        adapter.list_models = AsyncMock(return_value=[_mk_model("gpt-6.2-sol", "openai")])
        plan = _route("openai:plan", "openai", "plan", model="auto")
        plan["adapter"] = adapter
        svc.providers = [plan, _route("openai:api", "openai", "api", model="api-default")]
        cache = _cached([_mk_model("gpt-6.2-sol" if api_serves_model else "api-default", "openai")])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            await svc.prepare_plan_pin("gpt-6.2-sol", vendor, route)
            svc.set_model_preference("gpt-6.2-sol", vendor=vendor, route=route)
        assert svc.get_model_preference() == {"vendor": "openai", "route": route, "model": "gpt-6.2-sol"}
        assert adapter.list_models.await_count == (0 if api_serves_model else 1)

    @pytest.mark.asyncio
    async def test_vendor_pin_with_a_cold_api_catalog_does_not_require_plan_sign_in(self):
        from unittest.mock import AsyncMock
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter
        from kestrel_sovereign.llm.codex_app_server import CodexChatGPTAccountRequired

        svc = _make_service()
        adapter = CodexAdapter()
        adapter.list_models = AsyncMock(side_effect=CodexChatGPTAccountRequired("Plan signed out"))
        plan = _route("openai:plan", "openai", "plan", model="auto")
        plan["adapter"] = adapter
        svc.providers = [plan, _route("openai:api", "openai", "api", model="auto")]
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=_cached([])):
            await svc.prepare_plan_pin("api-model", "openai", None)
            svc.set_model_preference("api-model", vendor="openai")
        assert svc.get_model_preference() == {"vendor": "openai", "route": None, "model": "api-model"}
        adapter.list_models.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_warm_vendor_cache_does_not_block_live_plan_selection(self):
        from unittest.mock import AsyncMock

        from kestrel_sovereign.llm.codex_adapter import CodexAdapter
        from kestrel_sovereign.llm.model_cache import get_shared_model_cache

        svc = _make_service()
        adapter = CodexAdapter()
        adapter.list_models = AsyncMock(return_value=[_mk_model("gpt-6.2-sol", "openai")])
        plan = _route("openai:plan", "openai", "plan")
        plan.update(adapter=adapter, model="auto")
        svc.providers = [plan]
        get_shared_model_cache().set([_mk_model("gpt-5-mini", "openai")])

        models = await svc.discover_models_for_route("openai", "plan")
        assert [model.id for model in models] == ["gpt-6.2-sol"]
        adapter.list_models.assert_awaited_once()
        svc.set_model_preference("gpt-6.2-sol", vendor="openai", route="plan")
        assert svc.get_model_preference()["model"] == "gpt-6.2-sol"
        with pytest.raises(ValueError, match="route's catalog"):
            svc.set_model_preference("gpt-5-mini", vendor="openai", route="plan")

    def test_cold_plan_catalog_does_not_block_a_vendor_wide_api_pin(self):
        svc = _make_service()
        svc.providers = [_route("openai:plan", "openai", "plan"), _route("openai:api", "openai", "api")]
        svc._route_catalogs = {"openai:plan": []}
        cache = _cached([_mk_model("gpt-5-mini", "openai")])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            svc.set_model_preference("gpt-5-mini", vendor="openai")
        assert svc.get_model_preference()["model"] == "gpt-5-mini"

    @pytest.mark.asyncio
    async def test_plan_pin_uses_adapter_snapshot_over_the_services_older_catalog(self):
        from unittest.mock import AsyncMock
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter

        svc = _make_service()
        adapter = CodexAdapter()
        app = MagicMock(request=AsyncMock(return_value={"data": [{"model": "gpt-6.2-sol"}]}))
        await adapter._refresh_codex_models(app)
        plan = _route("openai:plan", "openai", "plan")
        plan.update(adapter=adapter, model="auto")
        svc.providers = [plan]
        svc._route_catalogs = {"openai:plan": [_mk_model("old-plan", "openai")]}
        svc.set_model_preference("gpt-6.2-sol", vendor="openai", route="plan")
        assert svc.get_model_preference()["model"] == "gpt-6.2-sol"
        with pytest.raises(ValueError, match="route's catalog"):
            svc.set_model_preference("old-plan", vendor="openai", route="plan")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failed_step", ["startup", "config/read"])
    async def test_failed_plan_catalog_refresh_refuses_new_pins(self, failed_step):
        from unittest.mock import AsyncMock
        from kestrel_sovereign.llm.codex_adapter import CodexAdapter
        from kestrel_sovereign.llm.codex_app_server import CodexChatGPTAccountRequired

        svc = _make_service()
        adapter = CodexAdapter()
        catalog = {"data": [{"model": "gpt-6.2-sol"}]}

        async def answer(method, *_args, **_kwargs):
            if method == "config/read":
                return {"config": {}, "origins": {}, "layers": []}
            return catalog

        app = MagicMock(ensure_started=AsyncMock(), request=AsyncMock(side_effect=answer))
        adapter._client = app
        plan = _route("openai:plan", "openai", "plan", model="auto")
        plan["adapter"] = adapter
        svc.providers = [plan]
        svc._route_catalogs = {"openai:plan": await adapter.list_models()}
        failure = CodexChatGPTAccountRequired("sign in")
        if failed_step == "startup":
            app.ensure_started.side_effect = failure
        else:
            async def request_with_failed_config(method, *_args, **_kwargs):
                if method == "config/read":
                    raise failure
                return catalog

            app.request.side_effect = request_with_failed_config
        with pytest.raises(CodexChatGPTAccountRequired):
            await adapter.list_models()
        with pytest.raises(ValueError, match="before its live Codex catalog is loaded"):
            svc.set_model_preference("gpt-6.2-sol", vendor="openai", route="plan")
        assert svc.get_model_preference()["model"] is None

    def test_populated_route_catalog_rejects_even_when_vendor_cache_empty(self):
        """Regression (codex P2): a POPULATED route-scoped catalog that proves
        the model unservable must reject BEFORE the vendor-cache fallback —
        otherwise an empty shared vendor cache on cold start would permit e.g.
        gpt-5-pro on openai:plan (the #1933 skew)."""
        svc = _make_service()
        svc.providers = [_route("openai:plan", "openai", "plan")]
        svc._route_catalogs = {"openai:plan": [_mk_model("gpt-5-codex", "openai")]}
        empty_cache = _cached([])  # shared vendor discovery not yet populated
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=empty_cache):
            # Served by the route's own catalog → ok even with empty vendor cache.
            svc.set_model_preference("gpt-5-codex", vendor="openai", route="plan")
            assert svc.get_model_preference()["model"] == "gpt-5-codex"
            # Not in the route catalog → rejected despite the empty vendor cache.
            with pytest.raises(ValueError):
                svc.set_model_preference("gpt-5-pro", vendor="openai", route="plan")

    def test_route_catalogs_built_when_unset(self):
        """Regression: a route-scoped route must be recognized even when
        ``_route_catalogs`` is unset at validate time.

        A cold synchronous caller must establish route scope without starting
        the Codex process. Explicit pins wait for async live discovery.
        """
        from unittest.mock import AsyncMock

        from kestrel_sovereign.llm.codex_adapter import CodexAdapter

        svc = _make_service()
        # _route_catalogs intentionally NOT set on the instance.
        assert not hasattr(svc, "_route_catalogs")

        codex_adapter = CodexAdapter()
        # Route-scoped catalog serves only gpt-5-codex; the broader vendor
        # catalog (below) additionally has gpt-5-pro, which must be rejected.
        codex_adapter.list_models = AsyncMock(
            return_value=[_mk_model("gpt-5-codex", "openai")]
        )
        svc.providers = [{
            "name": "openai:plan", "vendor": "openai", "route": "plan",
            "model": "auto", "adapter": codex_adapter,
        }]
        cache = _cached([
            _mk_model("gpt-5-codex", "openai"),
            _mk_model("gpt-5-pro", "openai"),
        ])
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            with pytest.raises(ValueError, match="live Codex catalog"):
                svc.set_model_preference("gpt-5-codex", vendor="openai", route="plan")
            codex_adapter.list_models.assert_not_awaited()
            assert svc._route_catalogs == {"openai:plan": []}
            asyncio.run(svc._build_route_catalogs())
            svc.set_model_preference("gpt-5-codex", vendor="openai", route="plan")
            assert svc.get_model_preference()["model"] == "gpt-5-codex"
            # Vendor-catalog-only (api-only) model → rejected on the plan route,
            # proving route catalogs were built despite starting unset.
            with pytest.raises(ValueError):
                svc.set_model_preference("gpt-5-pro", vendor="openai", route="plan")

    def test_route_catalogs_built_inside_running_loop(self):
        """The sync validator never blocks a running loop for live discovery."""
        from unittest.mock import AsyncMock

        from kestrel_sovereign.llm.codex_adapter import CodexAdapter

        async def _run():
            svc = _make_service()
            assert not hasattr(svc, "_route_catalogs")
            codex_adapter = CodexAdapter()
            codex_adapter.list_models = AsyncMock(
                return_value=[_mk_model("gpt-5-codex", "openai")]
            )
            svc.providers = [{
                "name": "openai:plan", "vendor": "openai", "route": "plan",
                "model": "auto", "adapter": codex_adapter,
            }]
            cache = _cached([
                _mk_model("gpt-5-codex", "openai"),
                _mk_model("gpt-5-pro", "openai"),  # api-only, NOT in codex cache
            ])
            with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
                with pytest.raises(ValueError, match="live Codex catalog"):
                    svc.set_model_preference("gpt-5-codex", vendor="openai", route="plan")
                codex_adapter.list_models.assert_not_awaited()
                await svc._build_route_catalogs()
                svc.set_model_preference("gpt-5-codex", vendor="openai", route="plan")
                assert svc.get_model_preference()["model"] == "gpt-5-codex"
                with pytest.raises(ValueError):
                    svc.set_model_preference("gpt-5-pro", vendor="openai", route="plan")

        asyncio.run(_run())

    def test_empty_discovery_permits_known_route(self):
        """Known route + empty catalog (pre-discovery) → permit, don't block."""
        svc = _make_service()
        svc.providers = [_route("openai:api", "openai", "api")]
        cache = _cached(None)  # discovery hasn't populated
        with patch("kestrel_sovereign.llm.model_cache.get_shared_model_cache", return_value=cache):
            svc.set_model_preference("gpt-5-future", vendor="openai", route="api")
        assert svc.get_model_preference()["model"] == "gpt-5-future"
