"""Focused contract tests for model/configuration endpoints."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


def _prepare_app(agent):
    from server import app

    @asynccontextmanager
    async def noop_lifespan(_app):
        yield

    original = {
        "lifespan": app.router.lifespan_context,
        "agent": getattr(app.state, "agent", None),
        "manager": getattr(app.state, "agent_manager", None),
    }
    app.router.lifespan_context = noop_lifespan
    app.state.agent = agent
    app.state.agent_manager = None
    return app, original


def _restore_app(app, original):
    app.router.lifespan_context = original["lifespan"]
    app.state.agent = original["agent"]
    app.state.agent_manager = original["manager"]


def _api_headers():
    return {"X-API-Key": "test-key"}


class _FakeAiohttpResponse:
    def __init__(self, status=200, payload=None):
        self.status = status
        self._payload = payload or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def json(self):
        return self._payload


class _FakeAiohttpSession:
    def __init__(self, posts=None, heads=None):
        self._posts = posts or {}
        self._heads = heads or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def post(self, url):
        response = self._posts.get(url)
        if isinstance(response, Exception):
            raise response
        if response is None:
            raise AssertionError(f"Unexpected POST url: {url}")
        return response

    def head(self, url):
        response = self._heads.get(url)
        if isinstance(response, Exception):
            raise response
        if response is None:
            raise AssertionError(f"Unexpected HEAD url: {url}")
        return response


def test_ipfs_status_reports_local_node_gateways_and_filecoin_adapter():
    from kestrel_sovereign.endpoints import models as model_endpoints

    local_api = f"{model_endpoints.get_ipfs_api_url()}/api/v0"
    test_cid = "QmYwAPJzv5CZsnA625s3Xf2nemtYgPpHdWEz79ojWnPbdG"

    local_posts = {
        f"{local_api}/id": _FakeAiohttpResponse(
            payload={"ID": "peer-123", "AgentVersion": "kubo/1.0.0"}
        ),
        f"{local_api}/version": _FakeAiohttpResponse(payload={"Version": "1.2.3"}),
        f"{local_api}/pin/ls?type=recursive": _FakeAiohttpResponse(
            payload={"Keys": {"bafy1": {"Type": "recursive"}, "bafy2": {"Type": "recursive"}}}
        ),
    }
    gateway_heads = {
        f"https://ipfs.io/ipfs/{test_cid}": _FakeAiohttpResponse(status=200),
        f"https://dweb.link/ipfs/{test_cid}": _FakeAiohttpResponse(status=503),
        f"https://cloudflare-ipfs.com/ipfs/{test_cid}": _FakeAiohttpResponse(status=200),
    }

    client_sessions = [
        _FakeAiohttpSession(posts=local_posts),
        _FakeAiohttpSession(heads=gateway_heads),
    ]
    filecoin_adapter = SimpleNamespace(cache_dir="/tmp/filecoin-cache")
    sovereign_adapter = SimpleNamespace(filecoin_adapter=filecoin_adapter)
    # The agent's own receipt names bafy1; the daemon also pins bafy2, which
    # no receipt of this agent names (#3226).
    receipt = SimpleNamespace(node_id="hash-1", properties={"ipfs_cid": "bafy1"})

    async def get_nodes_by_type(node_type):
        return [receipt] if node_type == "backup_artifact" else []

    storage = MagicMock(sovereign_adapter=sovereign_adapter)
    storage.privacy_config = None
    storage.get_nodes_by_type = get_nodes_by_type
    agent = MagicMock(storage=storage)

    app, original = _prepare_app(agent)
    try:
        with patch("kestrel_sovereign.endpoints.models.aiohttp.ClientSession", side_effect=client_sessions):
            with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
                with TestClient(app) as client:
                    response = client.get("/api/ipfs/status", headers=_api_headers())
        assert response.status_code == 200
        payload = response.json()
        assert payload["backup_tier"]["label"] == "sovereign-operated"
        assert payload["backup_tier"]["status"] == "decommissioned"
        # Reachability only: the node's identity and version, and the
        # daemon's full pin set, are the host's (#3226) — GET /api/ipfs/node.
        assert payload["local_node"] == {"available": True, "error": None}
        assert "details" not in payload["backup_tier"]
        assert payload["pinned_content"] == [{"cid": "bafy1", "type": "recursive"}]
        # X-API-Key is the sovereign credential on this app.
        assert payload["can_view_node"] is True
        assert len(payload["gateways"]) == 3
        assert payload["gateways"][0]["name"] == "ipfs.io"
        assert payload["gateways"][0]["available"] is True
        assert payload["gateways"][1]["name"] == "dweb.link"
        assert payload["gateways"][1]["available"] is False
        assert payload["filecoin_adapter"] == {"configured": True}
    finally:
        _restore_app(app, original)


def test_wallet_endpoint_prefers_wallet_agent_and_falls_back_to_identity_balance():
    wallet_agent = SimpleNamespace(balance=7, audit_reserve=3)
    storage = MagicMock()
    storage.get_node = AsyncMock(
        return_value=SimpleNamespace(properties={"initialBalance": 11})
    )

    with_wallet = MagicMock(wallet_agent=wallet_agent, storage=storage, agent_id="did:agent")
    fallback_agent = MagicMock(wallet_agent=None, storage=storage, agent_id="did:agent")

    for agent, expected_total in [(with_wallet, 10), (fallback_agent, 11)]:
        app, original = _prepare_app(agent)
        try:
            with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
                with TestClient(app) as client:
                    response = client.get("/api/wallet", headers=_api_headers())
            assert response.status_code == 200
            payload = response.json()
            assert payload["currency"] == "FIL"
            assert payload["total"] == expected_total
        finally:
            _restore_app(app, original)


def test_keys_endpoints_use_storage_contract_without_exposing_secrets():
    stored_at = datetime(2026, 3, 17, 12, 0, tzinfo=timezone.utc)
    existing_key = SimpleNamespace(
        id="key-1",
        provider_id="openai",
        is_active=True,
        quota_limit=1000,
        quota_used=120,
        created_at=stored_at,
    )
    storage = MagicMock(db=MagicMock())
    agent = MagicMock(storage=storage, agent_id="did:agent")
    service_key_storage = MagicMock()
    service_key_storage.list_keys = AsyncMock(return_value=[existing_key])

    # store_key is the single enforcement point (F196): insert-only, so a
    # duplicate provider raises KeyStorageError which the endpoint maps to 409.
    from kestrel_sovereign.security.exceptions import KeyStorageError

    async def _store_key(*, provider_id, api_key, quota_limit=None):
        if provider_id == "openai":
            raise KeyStorageError("key for openai exists — use rotate_service_key")
        return "key-2"

    service_key_storage.store_key = AsyncMock(side_effect=_store_key)

    app, original = _prepare_app(agent)
    try:
        with patch("kestrel_sovereign.security.service_key_storage.ServiceKeyStorage", return_value=service_key_storage):
            with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
                with TestClient(app) as client:
                    list_response = client.get("/api/keys", headers=_api_headers())
                    duplicate_response = client.post(
                        "/api/keys",
                        headers=_api_headers(),
                        json={"provider": "openai", "api_key": "sk-duplicate"},
                    )
                    create_response = client.post(
                        "/api/keys",
                        headers=_api_headers(),
                        json={"provider": "anthropic", "api_key": "sk-new", "quota_limit": 50},
                    )
        assert list_response.status_code == 200
        listed = list_response.json()
        assert listed["count"] == 1
        assert listed["keys"][0]["provider"] == "openai"
        assert "api_key" not in listed["keys"][0]
        assert duplicate_response.status_code == 409
        assert create_response.status_code == 200
        assert create_response.json()["key_id"] == "key-2"
        service_key_storage.store_key.assert_any_await(
            provider_id="anthropic",
            api_key="sk-new",
            quota_limit=50,
        )
    finally:
        _restore_app(app, original)


def test_keys_endpoints_refuse_privacy_hidden_persistent_storage():
    from kestrel_sovereign.privacy import PrivacyConfig

    storage = MagicMock(db=MagicMock())
    agent = MagicMock(storage=storage, agent_id="did:agent")
    agent.privacy_config = PrivacyConfig(storage="none", llm_location="local")

    app, original = _prepare_app(agent)
    try:
        with patch("kestrel_sovereign.security.service_key_storage.ServiceKeyStorage") as storage_cls:
            with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
                with TestClient(app) as client:
                    list_response = client.get("/api/keys", headers=_api_headers())
                    create_response = client.post(
                        "/api/keys",
                        headers=_api_headers(),
                        json={"provider": "openai", "api_key": "sk-nope"},
                    )

        assert list_response.status_code == 403
        assert create_response.status_code == 403
        assert "privacy mode" in list_response.json()["detail"]
        storage_cls.assert_not_called()
    finally:
        _restore_app(app, original)


def test_key_read_endpoints_keep_empty_shape_when_storage_absent():
    storage = SimpleNamespace()
    agent = MagicMock(storage=storage, agent_id="did:agent")

    app, original = _prepare_app(agent)
    try:
        with patch("kestrel_sovereign.security.service_key_storage.ServiceKeyStorage") as storage_cls:
            with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
                with TestClient(app) as client:
                    keys_response = client.get("/api/keys", headers=_api_headers())
                    usage_response = client.get(
                        "/api/keys/openai/usage",
                        headers=_api_headers(),
                    )

        assert keys_response.status_code == 200
        assert keys_response.json() == {"keys": [], "count": 0}
        assert usage_response.status_code == 200
        assert usage_response.json() == {
            "provider": "openai",
            "usage": [],
            "count": 0,
            "days": 30,
        }
        storage_cls.assert_not_called()
    finally:
        _restore_app(app, original)


def test_key_write_endpoint_still_errors_when_storage_absent():
    storage = SimpleNamespace()
    agent = MagicMock(storage=storage, agent_id="did:agent")

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                delete_response = client.delete(
                    "/api/keys/openai",
                    headers=_api_headers(),
                )

        assert delete_response.status_code == 503
        assert delete_response.json()["detail"] == "Storage not available"
    finally:
        _restore_app(app, original)


def test_key_update_delete_and_usage_endpoints_preserve_provider_contracts():
    key = SimpleNamespace(
        id="key-1",
        provider_id="openai",
        is_active=True,
        quota_limit=1000,
        quota_used=120,
        created_at=None,
    )
    usage = SimpleNamespace(
        id="usage-1",
        operation="chat.completion",
        units_consumed=42,
        cost_estimate_usd=0.12,
        recorded_at=datetime(2026, 3, 17, 13, 0, tzinfo=timezone.utc),
    )
    db = MagicMock()
    db.execute = AsyncMock()
    storage = MagicMock(db=db)
    agent = MagicMock(storage=storage, agent_id="did:agent")
    service_key_storage = MagicMock()
    service_key_storage.list_keys = AsyncMock(return_value=[key])
    service_key_storage.get_usage = AsyncMock(return_value=[usage])

    app, original = _prepare_app(agent)
    try:
        with patch("kestrel_sovereign.security.service_key_storage.ServiceKeyStorage", return_value=service_key_storage):
            with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
                with TestClient(app) as client:
                    update_response = client.patch(
                        "/api/keys/openai",
                        headers=_api_headers(),
                        json={"quota_limit": 250, "is_active": False},
                    )
                    usage_response = client.get(
                        "/api/keys/openai/usage?days=14",
                        headers=_api_headers(),
                    )
                    delete_response = client.delete("/api/keys/openai", headers=_api_headers())
        assert update_response.status_code == 200
        db.execute.assert_any_await(
            "UPDATE agent_service_keys SET quota_limit = ?, is_active = ? WHERE id = ?",
            (250, 0, "key-1"),
        )
        assert usage_response.status_code == 200
        usage_payload = usage_response.json()
        assert usage_payload["provider"] == "openai"
        assert usage_payload["days"] == 14
        assert usage_payload["usage"][0]["operation"] == "chat.completion"
        assert delete_response.status_code == 200
        db.execute.assert_any_await(
            "DELETE FROM agent_service_keys WHERE id = ?",
            ("key-1",),
        )
    finally:
        _restore_app(app, original)


def test_models_endpoint_groups_results_and_rejects_invalid_category():
    model_one = MagicMock()
    model_one.provider = "openai"
    model_one.is_featured = True
    model_one.to_dict.return_value = {"id": "gpt-5-mini", "provider": "openai"}
    model_two = MagicMock()
    model_two.provider = "anthropic"
    model_two.is_featured = False
    model_two.to_dict.return_value = {"id": "claude-sonnet", "provider": "anthropic"}

    llm_service = MagicMock()
    llm_service.discover_all_models = AsyncMock(return_value=[model_one, model_two])
    llm_service.get_active_model_id = MagicMock(return_value="openai/gpt-5-mini")
    agent = MagicMock(llm_service=llm_service)

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                ok_response = client.get(
                    "/api/models?providers=openai,anthropic&featured_only=true",
                    headers=_api_headers(),
                )
                bad_response = client.get(
                    "/api/models?category=forbidden",
                    headers=_api_headers(),
                )
        assert ok_response.status_code == 200
        payload = ok_response.json()
        assert payload["count"] == 2
        assert payload["default"] == "openai/gpt-5-mini"
        assert set(payload["by_vendor"]) == {"openai", "anthropic"}
        assert payload["featured"] == [{"id": "gpt-5-mini", "provider": "openai"}]
        llm_service.discover_all_models.assert_awaited_once()
        assert bad_response.status_code == 400
        assert "Invalid category" in bad_response.json()["detail"]
    finally:
        _restore_app(app, original)


@pytest.mark.parametrize("partial_publication", [False, True])
def test_stale_models_endpoint_preserves_cached_discovery_only_embedding_route(partial_publication):
    """A stale fast response must not temporarily hide a discovered route."""
    from kestrel_sovereign.llm.model_cache import get_shared_model_cache
    from kestrel_sovereign.llm.model_metadata import ModelInfo
    from tests.utils.process_local_llm_service import process_local_service

    chat_model = MagicMock()
    chat_model.provider = "openrouter"
    chat_model.is_featured = True
    chat_model.to_dict.return_value = {"id": "chat-model", "provider": "openrouter"}

    llm_service = process_local_service([{
        "name": "openrouter:api",
        "vendor": "openrouter",
        "route": "api",
        "model": "chat-model",
        "capabilities": {"supports_embeddings": False},
    }])
    llm_service.discover_all_models = AsyncMock(return_value=[chat_model])
    llm_service.discover_embedding_models = AsyncMock(return_value=[])
    llm_service.get_active_model_id = MagicMock(return_value="openrouter/chat-model")
    llm_service._embedding_discovery_cache = [
        SimpleNamespace(route="openrouter:api")
    ]
    agent = MagicMock(llm_service=llm_service)

    cache = get_shared_model_cache()
    cache.clear()
    cache.set_stale([chat_model])
    if partial_publication:
        cache.set([ModelInfo(id="fresh-google", provider="google", display_name="Fresh Google")],
                  covered_vendors=frozenset({"google"}))
    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.get("/api/models", headers=_api_headers())
        assert response.status_code == 200
        route = response.json()["routes"][0]
        assert route["supports_embeddings"] is True
        llm_service.discover_embedding_models.assert_not_awaited()
    finally:
        cache.clear()
        _restore_app(app, original)


def test_models_endpoint_scopes_list_to_vendor_route():
    """``/api/models?vendor=openai&route=plan`` must draw the list from the
    route-scoped discovery, not the flattened vendor discovery (#2262)."""
    plan_model = MagicMock()
    plan_model.provider = "openai"
    plan_model.is_featured = True
    plan_model.to_dict.return_value = {"id": "gpt-5.5", "provider": "openai"}

    llm_service = MagicMock()
    llm_service.discover_models_for_route = AsyncMock(return_value=[plan_model])
    llm_service.discover_all_models = AsyncMock(return_value=[])
    llm_service.get_active_model_id = MagicMock(return_value="openai:plan/gpt-5.5")
    agent = MagicMock(llm_service=llm_service)

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                scoped = client.get(
                    "/api/models?vendor=openai&route=plan",
                    headers=_api_headers(),
                )
                bad = client.get(
                    "/api/models?route=plan",
                    headers=_api_headers(),
                )
        assert scoped.status_code == 200
        payload = scoped.json()
        assert payload["count"] == 1
        assert set(payload["by_vendor"]) == {"openai"}
        llm_service.discover_models_for_route.assert_awaited_once_with(
            "openai",
            "plan",
            use_cache=True,
            featured_only=False,
            category=None,
        )
        # The vendor-scoped path must NOT fall through to global discovery.
        llm_service.discover_all_models.assert_not_awaited()
        # route without vendor is a 400.
        assert bad.status_code == 400
    finally:
        _restore_app(app, original)


def test_plan_models_endpoint_reports_chatgpt_sign_in_required():
    from kestrel_sovereign.llm.codex_app_server import CodexChatGPTAccountRequired

    detail = "openai:plan requires a signed-in ChatGPT account."
    service = MagicMock()
    service.discover_models_for_route = AsyncMock(
        side_effect=CodexChatGPTAccountRequired(detail),
    )
    app, original = _prepare_app(MagicMock(llm_service=service))
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.get(
                    "/api/models?vendor=openai&route=plan", headers=_api_headers(),
                )
        assert response.status_code == 409
        assert response.json()["detail"] == detail
    finally:
        _restore_app(app, original)


def test_current_and_set_model_endpoints_share_runtime_preference_contract():
    # Simulate a realistic set→get roundtrip: the endpoint now re-reads the
    # persisted mandate after set_model_preference (so auto-resolution or
    # normalization inside the service is reflected in the response).
    _state = {"vendor": "openai", "model": "gpt-5-mini", "route": None}

    def _set(model, vendor=None, route=None):
        _state["vendor"] = vendor
        _state["model"] = model
        _state["route"] = route

    llm_service = MagicMock()
    llm_service.get_model_preference = MagicMock(side_effect=lambda: dict(_state))
    llm_service.providers = [
        {"name": "anthropic:api", "vendor": "anthropic", "route": "api", "model": "claude-sonnet"}
    ]
    llm_service.set_model_preference = MagicMock(side_effect=_set)
    agent = MagicMock(llm_service=llm_service)

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                current_response = client.get("/api/model/current", headers=_api_headers())
                set_response = client.post(
                    "/api/model/set",
                    headers=_api_headers(),
                    json={"model": "anthropic/claude-opus"},
                )
                set_composite_response = client.post(
                    "/api/model/set",
                    headers=_api_headers(),
                    json={"model": "anthropic:plan/claude-opus"},
                )
                missing_response = client.post(
                    "/api/model/set",
                    headers=_api_headers(),
                    json={},
                )
        assert current_response.status_code == 200
        assert current_response.json() == {
            "model": "openai/gpt-5-mini",
            "vendor": "openai",
            "route": None,
            "model_name": "gpt-5-mini",
            "is_auto": False,
        }
        assert set_response.status_code == 200
        assert set_response.json()["full_model"] == "anthropic/claude-opus"
        assert set_composite_response.status_code == 200
        assert set_composite_response.json()["full_model"] == "anthropic:plan/claude-opus"
        # Vendor-only and composite-route forms both call set_model_preference
        # with the parsed vendor/route/model triple.
        llm_service.set_model_preference.assert_any_call("claude-opus", "anthropic", None)
        llm_service.set_model_preference.assert_any_call("claude-opus", "anthropic", "plan")
        assert missing_response.status_code == 400
        assert missing_response.json()["detail"] == "'model' field is required."
    finally:
        _restore_app(app, original)


@pytest.mark.parametrize("route", ["plan", None])
def test_set_model_endpoint_refreshes_an_explicit_plan_pin_before_saving(route):
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.llm.service import LLMService

    service = MagicMock()
    service.providers = [{"name": "openai:plan", "vendor": "openai", "adapter": CodexAdapter()}]
    service._filter_providers_by_selector = LLMService._filter_providers_by_selector
    service.prepare_plan_pin = LLMService.prepare_plan_pin.__get__(service)
    service.discover_models_for_route = AsyncMock()
    service.get_model_preference.return_value = {
        "vendor": "openai", "model": "gpt-6.2-sol", "route": route,
    }

    def save(*args):
        service.discover_models_for_route.assert_awaited_once_with("openai", "plan")

    service.set_model_preference.side_effect = save
    app, original = _prepare_app(MagicMock(llm_service=service))
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.post(
                    "/api/model/set", json={"model": "gpt-6.2-sol", "vendor": "openai", "route": route},
                    headers=_api_headers(),
                )
        assert response.status_code == 200
        selector = "openai:plan" if route else "openai"
        assert response.json()["full_model"] == f"{selector}/gpt-6.2-sol"
        service.set_model_preference.assert_called_once_with("gpt-6.2-sol", "openai", route)
    finally:
        _restore_app(app, original)


def test_set_model_endpoint_rechecks_a_bare_plan_model_before_persisting():
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.llm.model_metadata import ModelInfo
    from tests.utils.process_local_llm_service import process_local_service

    adapter = CodexAdapter()
    service = process_local_service([{
        "name": "openai:plan", "vendor": "openai", "route": "plan", "model": "auto", "adapter": adapter,
    }])
    service._route_catalogs = {"openai:plan": [
        ModelInfo(id="retired-model", provider="openai", display_name="Retired Model"),
    ]}

    async def refresh(vendor, route):
        assert (vendor, route) == ("openai", "plan")
        adapter.invalidate_model_catalog()
        return []

    service.discover_models_for_route = AsyncMock(side_effect=refresh)
    app, original = _prepare_app(MagicMock(llm_service=service))
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.post("/api/model/set", json={"model": "retired-model"}, headers=_api_headers())
        assert response.status_code == 400
        assert "discovery catalog has no match" in response.json()["detail"]
        assert not service.get_model_preference()
        service.discover_models_for_route.assert_awaited_once_with("openai", "plan")
    finally:
        _restore_app(app, original)


def test_set_model_endpoint_rechecks_a_vendor_wide_pin_known_only_to_plan():
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.llm.model_metadata import ModelInfo
    from tests.utils.process_local_llm_service import process_local_service

    adapter = CodexAdapter()
    service = process_local_service([
        {"name": "openai:plan", "vendor": "openai", "route": "plan", "model": "auto", "adapter": adapter},
        {"name": "openai:api", "vendor": "openai", "route": "api", "model": "api-model", "adapter": MagicMock()},
    ])
    service._route_catalogs = {"openai:plan": [
        ModelInfo(id="retired-model", provider="openai", display_name="Retired Model"),
    ]}

    async def refresh(_vendor, _route):
        adapter.invalidate_model_catalog()
        return []

    service.discover_models_for_route = AsyncMock(side_effect=refresh)
    app, original = _prepare_app(MagicMock(llm_service=service))
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.post("/api/model/set", json={"vendor": "openai", "model": "retired-model"}, headers=_api_headers())
        assert response.status_code == 400
        assert "live openai:plan catalog" in response.json()["detail"]
        assert not service.get_model_preference()
        service.discover_models_for_route.assert_awaited_once_with("openai", "plan")
    finally:
        _restore_app(app, original)


def test_auto_plan_pin_needs_no_live_account_for_a_no_op():
    from kestrel_sovereign.llm.codex_app_server import CodexChatGPTAccountRequired
    from tests.utils.process_local_llm_service import process_local_service

    service = process_local_service([{"name": "openai:plan", "vendor": "openai", "route": "plan", "model": "auto"}])
    service.discover_models_for_route = AsyncMock(side_effect=CodexChatGPTAccountRequired("signed out"))
    service._mandate_preference = {"model": "previous-pin", "vendor": "openai", "route": "plan"}
    app, original = _prepare_app(MagicMock(llm_service=service))
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.post("/api/model/set", json={"model": "openai:plan/auto"}, headers=_api_headers())
        assert response.status_code == 200
        assert response.json()["full_model"] == "openai:plan/previous-pin"
        service.discover_models_for_route.assert_not_awaited()
    finally:
        _restore_app(app, original)


def test_embedding_settings_endpoints_round_trip_and_expose_dims():
    """#2263 — GET reports the resolved embedding state (incl. dim fields);
    POST sets/clears the embedding_route and echoes the updated settings."""
    _state = {"embedding_route": None}

    def _set(route, persist=True, force=False):
        _state["embedding_route"] = route

    def _settings():
        return {
            "embedding_route": _state["embedding_route"],
            "resolved_route": _state["embedding_route"] or "openai:api",
            "embedding_model": "text-embedding-3-small",
            "embedding_dim": 1536,
            "kestrel_embedding_dim": 768,
        }

    llm_service = MagicMock()
    # The endpoint now uses the async, live-probing setter (#2326).
    llm_service.aset_embedding_route = AsyncMock(side_effect=_set)
    llm_service.get_embedding_settings = MagicMock(side_effect=_settings)
    # The endpoints now resolve the active route through the async single
    # resolver (#2372) before reading; mirror the sync stub for it.
    llm_service.aget_embedding_settings = AsyncMock(side_effect=_settings)
    agent = MagicMock(llm_service=llm_service)

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                get_response = client.get(
                    "/api/embedding/settings", headers=_api_headers()
                )
                set_response = client.post(
                    "/api/embedding/settings",
                    headers=_api_headers(),
                    json={"embedding_route": "ollama:local"},
                )
                clear_response = client.put(
                    "/api/embedding/settings",
                    headers=_api_headers(),
                    json={"embedding_route": None},
                )
                missing_response = client.post(
                    "/api/embedding/settings",
                    headers=_api_headers(),
                    json={},
                )
        assert get_response.status_code == 200
        body = get_response.json()
        assert body["embedding_route"] is None
        assert body["embedding_dim"] == 1536
        assert body["kestrel_embedding_dim"] == 768

        assert set_response.status_code == 200
        assert set_response.json()["embedding_route"] == "ollama:local"
        llm_service.aset_embedding_route.assert_any_call("ollama:local", force=False)

        assert clear_response.status_code == 200
        assert clear_response.json()["embedding_route"] is None
        llm_service.aset_embedding_route.assert_any_call(None, force=False)

        assert missing_response.status_code == 400
    finally:
        _restore_app(app, original)


def test_embedding_settings_post_round_trip_for_none_off_state():
    """#2287 — POST ``embedding_route="none"`` is a first-class off-switch:
    it round-trips through the endpoint (no ValueError), and GET reports the
    off state (embedding_route == "none", null resolved fields) while still
    exposing ``kestrel_embedding_dim``."""
    _state = {"embedding_route": None}

    def _set(route, persist=True, force=False):
        _state["embedding_route"] = route

    def _settings():
        off = _state["embedding_route"] == "none"
        return {
            "embedding_route": _state["embedding_route"],
            "resolved_route": None if off else (
                _state["embedding_route"] or "openai:api"
            ),
            "embedding_model": None if off else "text-embedding-3-small",
            "embedding_dim": None if off else 1536,
            "kestrel_embedding_dim": 768,
        }

    llm_service = MagicMock()
    llm_service.aset_embedding_route = AsyncMock(side_effect=_set)
    llm_service.get_embedding_settings = MagicMock(side_effect=_settings)
    llm_service.aget_embedding_settings = AsyncMock(side_effect=_settings)
    agent = MagicMock(llm_service=llm_service)

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                set_response = client.post(
                    "/api/embedding/settings",
                    headers=_api_headers(),
                    json={"embedding_route": "none"},
                )
                get_response = client.get(
                    "/api/embedding/settings", headers=_api_headers()
                )
        assert set_response.status_code == 200
        set_body = set_response.json()
        assert set_body["embedding_route"] == "none"
        assert set_body["resolved_route"] is None
        assert set_body["embedding_dim"] is None
        # Off does not erase the deployment's stored dimension.
        assert set_body["kestrel_embedding_dim"] == 768
        llm_service.aset_embedding_route.assert_any_call("none", force=False)

        assert get_response.status_code == 200
        get_body = get_response.json()
        assert get_body["embedding_route"] == "none"
        assert get_body["resolved_route"] is None
        assert get_body["kestrel_embedding_dim"] == 768
    finally:
        _restore_app(app, original)


def test_embedding_settings_post_surfaces_validation_error():
    """#2263/#2326 — a ValueError from the (async) setter (unknown/non-embedding
    route, or a failed live probe) becomes a 400 with the reason, not a 500."""
    llm_service = MagicMock()
    llm_service.aset_embedding_route = AsyncMock(
        side_effect=ValueError("no configured route matches 'gemini:api'.")
    )
    agent = MagicMock(llm_service=llm_service)

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/embedding/settings",
                    headers=_api_headers(),
                    json={"embedding_route": "gemini:api"},
                )
        assert resp.status_code == 400
        assert "no configured route matches" in resp.json()["detail"]
    finally:
        _restore_app(app, original)


def test_embedding_settings_post_rejects_non_string_route():
    """#2286 — a non-string ``embedding_route`` (int/list/dict) is bad input
    and must return 400, not fall through to a 500. The setter must
    never be reached with a non-string value."""
    llm_service = MagicMock()
    llm_service.aset_embedding_route = AsyncMock()
    agent = MagicMock(llm_service=llm_service)

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                for bad in (42, ["ollama:local"], {"route": "ollama:local"}):
                    resp = client.post(
                        "/api/embedding/settings",
                        headers=_api_headers(),
                        json={"embedding_route": bad},
                    )
                    assert resp.status_code == 400, bad
                    assert "must be a string or null" in resp.json()["detail"]
        llm_service.aset_embedding_route.assert_not_called()
    finally:
        _restore_app(app, original)


# ---------------------------------------------------------------------------
# Three-tier key panel endpoints (resources.js) — see #735
# ---------------------------------------------------------------------------


def _local_sqlite_agent(has_key: bool = False):
    """Agent fixture simulating a local-sovereign SQLite deployment.

    No Postgres pool is available — BYOK/platform storage is not configured.
    ``has_key`` toggles whether ServiceKeyStorage reports the agent having
    a provisioned key for the queried provider.
    """
    db = MagicMock()
    db.backend = MagicMock()
    db.backend_type = "sqlite"  # No asyncpg pool on this backend
    storage = MagicMock(db=db)
    agent = MagicMock(storage=storage, agent_id="did:agent")
    service_key_storage = MagicMock()
    service_key_storage.has_key = AsyncMock(return_value=has_key)
    return agent, service_key_storage


def test_available_sources_reports_only_agent_tier_on_sqlite_deployments():
    """Regression for #735.  Local-sovereign Kestrel has no pool, so user/
    platform tiers must report False — and the badge shows "Agent Key" only
    when the local ServiceKeyStorage actually has that provider."""
    agent, service_key_storage = _local_sqlite_agent(has_key=True)

    app, original = _prepare_app(agent)
    try:
        with patch(
            "kestrel_sovereign.security.service_key_storage.ServiceKeyStorage",
            return_value=service_key_storage,
        ):
            with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
                with TestClient(app) as client:
                    response = client.get(
                        "/api/keys/available-sources?provider=openrouter",
                        headers=_api_headers(),
                    )
        assert response.status_code == 200
        payload = response.json()
        assert payload["provider"] == "openrouter"
        assert payload["sources"] == {"agent": True, "user": False, "platform": False}
        assert payload["platform_margin"] is None
        service_key_storage.has_key.assert_awaited_once_with(provider_id="openrouter")
    finally:
        _restore_app(app, original)


def test_available_sources_returns_all_false_when_agent_has_no_key():
    agent, service_key_storage = _local_sqlite_agent(has_key=False)

    app, original = _prepare_app(agent)
    try:
        with patch(
            "kestrel_sovereign.security.service_key_storage.ServiceKeyStorage",
            return_value=service_key_storage,
        ):
            with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
                with TestClient(app) as client:
                    response = client.get(
                        "/api/keys/available-sources?provider=openai",
                        headers=_api_headers(),
                    )
        assert response.status_code == 200
        payload = response.json()
        assert payload["sources"] == {"agent": False, "user": False, "platform": False}
    finally:
        _restore_app(app, original)


def test_list_user_keys_returns_empty_on_local_sqlite_deployment():
    """The Resources panel must see an empty list (not a 405) so the
    "No personal keys added" empty state renders."""
    agent, _ = _local_sqlite_agent()

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.get("/api/keys/user", headers=_api_headers())
        assert response.status_code == 200
        payload = response.json()
        assert payload == {"keys": [], "count": 0, "available": False}
    finally:
        _restore_app(app, original)


def test_add_user_key_returns_503_on_local_deployments_with_clear_message():
    agent, _ = _local_sqlite_agent()

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.post(
                    "/api/keys/user",
                    headers=_api_headers(),
                    json={"provider": "openrouter", "api_key": "sk-x", "passphrase": "longenough"},
                )
        assert response.status_code == 503
        assert "Agent Keys" in response.json()["detail"]
    finally:
        _restore_app(app, original)


def test_verify_user_passphrase_returns_not_available_on_local_deployments():
    agent, _ = _local_sqlite_agent()

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.post(
                    "/api/keys/user/verify",
                    headers=_api_headers(),
                    json={"passphrase": "anything"},
                )
        assert response.status_code == 200
        payload = response.json()
        assert payload["valid"] is False
        assert payload["available"] is False
    finally:
        _restore_app(app, original)


def test_delete_user_key_returns_503_on_local_deployments():
    agent, _ = _local_sqlite_agent()

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.delete(
                    "/api/keys/user/openrouter",
                    headers=_api_headers(),
                )
        assert response.status_code == 503
        assert "platform" in response.json()["detail"].lower()
    finally:
        _restore_app(app, original)


def test_platform_access_returns_empty_on_local_deployments():
    """No vending-machine providers on SQLite; the panel shows the graceful
    empty state instead of a 405."""
    agent, _ = _local_sqlite_agent()

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.get("/api/keys/platform", headers=_api_headers())
        assert response.status_code == 200
        payload = response.json()
        assert payload == {"providers": [], "available": False}
    finally:
        _restore_app(app, original)


def test_available_sources_requires_provider_query_param():
    """Missing provider should 422, not 500."""
    agent, _ = _local_sqlite_agent()

    app, original = _prepare_app(agent)
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app) as client:
                response = client.get(
                    "/api/keys/available-sources",
                    headers=_api_headers(),
                )
        assert response.status_code == 422
    finally:
        _restore_app(app, original)
