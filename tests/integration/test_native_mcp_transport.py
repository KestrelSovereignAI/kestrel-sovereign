"""Official MCP client and HTTP transport retain standard discovery and audience."""

from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from mcp import Client
from mcp.client.auth.utils import get_client_metadata_scopes
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthMetadata, ProtectedResourceMetadata
from starlette.applications import Starlette

from kestrel_sovereign.mcp_server.transport import (
    NativeMCPHTTP,
    NativeMCPHTTPRegistry,
    NativeMCPServer,
)
from tests.integration.test_native_mcp_consent import RESOURCE
from tests.integration.test_native_mcp_consent import consent_http as _consent_http
from tests.integration.test_native_mcp_consent import native_pg as _native_pg
from tests.integration.test_native_mcp_oauth_http import approved_code, authorization_request, code_request

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
consent_http = _consent_http
native_pg = _native_pg


def runtime(boundary):
    return NativeMCPServer(boundary[6], name="Owned MCP agent",
        consent_url="https://kestrel.example/console/mcp/consent")


async def test_native_resource_challenge_and_pathful_issuer_discovery(consent_http):
    native = runtime(consent_http)
    async with (native.app.router.lifespan_context(native.app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=native.app),
            base_url="https://kestrel.example") as client):
        denied = await client.post(RESOURCE, json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert denied.status_code == 401
        resource_metadata = "https://kestrel.example/.well-known/oauth-protected-resource/mcp/owned"
        assert resource_metadata in denied.headers["www-authenticate"]
        response = await client.get(resource_metadata)
        assert response.status_code == 200, response.text
        metadata = response.json()
        assert metadata["resource"] == RESOURCE
        assert metadata["authorization_servers"] == [RESOURCE + "/oauth"]
        assert metadata["scopes_supported"] == ["memory:read", "memory:write"]
        issuer = await client.get("/.well-known/oauth-authorization-server/mcp/owned/oauth")
        assert issuer.status_code == 200, issuer.text
        value = issuer.json()
        assert value["issuer"] == RESOURCE + "/oauth"
        assert value["token_endpoint"] == RESOURCE + "/oauth/token"
        assert value["authorization_endpoint"] == RESOURCE + "/oauth/authorize"
        assert value["scopes_supported"] == metadata["scopes_supported"]
        assert value["code_challenge_methods_supported"] == ["S256"]
        assert value["authorization_response_iss_parameter_supported"] is True
        assert "registration_endpoint" not in value
        assert urlsplit(value["revocation_endpoint"]).path == "/mcp/owned/oauth/revoke"


@pytest.mark.parametrize("consent_http", [{
    "backend": "sqlite",
    "clients": [{
        "client_id": "owned-provider", "client_name": "Owned writer",
        "redirect_uris": ["https://provider.example/callback"],
        "scopes": ["memory:read", "memory:write"], "client_secret": "owned-secret",
    }, {
        "client_id": "owned-reader", "client_name": "Owned reader",
        "redirect_uris": ["https://provider.example/callback"],
        "scopes": ["memory:read"], "token_endpoint_auth_method": "none",
    }],
}], indirect=True, ids=["distinct-client-scopes"])
async def test_native_discovery_keeps_each_clients_registered_scope_defaults(consent_http):
    native = runtime(consent_http)
    async with (native.app.router.lifespan_context(native.app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=native.app),
            base_url="https://kestrel.example") as client):
        resource = ProtectedResourceMetadata.model_validate(
            (await client.get("/.well-known/oauth-protected-resource/mcp/owned")).raise_for_status().json())
        issuer = OAuthMetadata.model_validate(
            (await client.get("/.well-known/oauth-authorization-server/mcp/owned/oauth")).raise_for_status().json())
        selected = get_client_metadata_scopes(None, resource, issuer)
        for client_id, expected in (("owned-provider", ["memory:read", "memory:write"]), ("owned-reader", ["memory:read"])):
            params = {**authorization_request(), "client_id": client_id}
            if selected:
                params["scope"] = selected
            else:
                params.pop("scope")
            response = await client.get(str(issuer.authorization_endpoint), params=params)
            assert response.status_code == 302
            query = parse_qs(urlsplit(response.headers["location"]).query)
            assert "request" in query, query.get("error")
            pending = await consent_http[1].read(query["request"][0])
            assert pending.parameters.scopes == expected
        assert resource.scopes_supported is None
        assert issuer.scopes_supported is None


async def test_actual_official_client_uses_native_authenticated_streamable_http(consent_http):
    native = runtime(consent_http)
    code = await approved_code(consent_http)
    async with (native.app.router.lifespan_context(native.app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=native.app),
            base_url="https://kestrel.example") as http):
        response = await http.post(RESOURCE + "/oauth/token", data=code_request(code))
        assert response.status_code == 200, response.text
        http.headers["authorization"] = "Bearer " + response.json()["access_token"]
        async with Client(streamable_http_client(RESOURCE, http_client=http), mode="2026-07-28") as client:
            assert (await client.list_tools()).tools == []
        foreign = await http.post(RESOURCE + "/another-agent", json={"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert foreign.status_code == 404


async def test_native_oauth_body_limit_refuses_before_code_consumption(consent_http):
    native = runtime(consent_http)
    code = await approved_code(consent_http)
    async with (native.app.router.lifespan_context(native.app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=native.app),
            base_url="https://kestrel.example") as client):
        response = await client.post(RESOURCE + "/oauth/token", content=b"x" * (consent_http[1].policy.max_request_bytes + 1),
            headers={"content-type": "application/x-www-form-urlencoded"})
        assert response.status_code == 413
        response = await client.post(RESOURCE + "/oauth/token", data=code_request(code))
        assert response.status_code == 200, response.text


async def test_host_mount_and_classification_share_original_native_routes(consent_http):
    native = runtime(consent_http)
    host = Starlette()
    registry = NativeMCPHTTPRegistry(host)
    original = NativeMCPHTTP("owned", native)
    registry.publish(original)
    path = urlsplit(RESOURCE).path
    scope = {"type": "http", "path": path, "root_path": "", "method": "POST", "app": host}
    assert registry.admits(scope)
    assert not registry.admits({**scope, "path": path + "/another-agent"})
    async with (native.app.router.lifespan_context(native.app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=host),
            base_url="https://kestrel.example") as http):
        denied = await http.post(RESOURCE, headers={"x-api-key": "owned-mcp-consent-sovereign-key"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert denied.status_code == 401, "Host API credentials became native MCP authority"
        metadata = await http.get("/.well-known/oauth-protected-resource" + path)
        assert metadata.status_code == 200 and metadata.json()["resource"] == RESOURCE
        replacement = NativeMCPHTTP("owned", native)
        registry.publish(replacement)
        assert not registry.withdraw(original)
        assert registry.is_current(replacement)
        assert registry.withdraw(replacement)
        withdrawn = await http.post(RESOURCE, json={"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert withdrawn.status_code == 404
        assert not registry.admits(scope)
