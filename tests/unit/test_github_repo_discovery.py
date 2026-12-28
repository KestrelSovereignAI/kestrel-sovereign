import httpx
import pytest
from fastapi import FastAPI

from kestrel_sovereign.endpoints import github as github_endpoints


@pytest.fixture(autouse=True)
def clear_cache():
    github_endpoints.clear_repo_cache()
    yield
    github_endpoints.clear_repo_cache()


@pytest.mark.asyncio
async def test_discovers_org_repos_with_configured_includes_and_excludes(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")
    monkeypatch.setattr(
        github_endpoints,
        "load_section",
        lambda section: {
            "orgs": ["KestrelSovereignAI"],
            "include_repos": ["jaslogic1/RemoteCares"],
            "exclude_repos": ["KestrelSovereignAI/private-scratch"],
        },
        raising=False,
    )

    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        assert request.headers["Authorization"] == "token ghp_test"
        assert request.url.params["type"] == "all"
        return httpx.Response(
            200,
            json=[
                {"full_name": "KestrelSovereignAI/kestrel-sovereign"},
                {"full_name": "KestrelSovereignAI/private-scratch"},
            ],
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        repos = await github_endpoints.discover_accessible_repos(client=client)

    assert repos == [
        "jaslogic1/RemoteCares",
        "KestrelSovereignAI/kestrel-sovereign",
    ]
    expected_url = (
        "https://api.github.com/orgs/KestrelSovereignAI/repos"
        "?type=all&per_page=100&page=1"
    )
    assert seen_urls == [
        expected_url,
    ]


@pytest.mark.asyncio
async def test_include_private_false_requests_public_org_repos(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")
    monkeypatch.setattr(
        github_endpoints,
        "load_section",
        lambda section: {"orgs": ["KestrelSovereignAI"]},
        raising=False,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["type"] == "public"
        return httpx.Response(200, json=[])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        repos = await github_endpoints.discover_accessible_repos(
            include_private=False,
            client=client,
        )

    assert repos == []


@pytest.mark.asyncio
async def test_repo_discovery_cache_avoids_repeat_github_calls(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")
    monkeypatch.setattr(
        github_endpoints,
        "load_section",
        lambda section: {"orgs": ["KestrelSovereignAI"]},
        raising=False,
    )

    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json=[{"full_name": "KestrelSovereignAI/kestrel-sovereign"}],
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        first = await github_endpoints.discover_accessible_repos(client=client)
        second = await github_endpoints.discover_accessible_repos(client=client)

    assert first == ["KestrelSovereignAI/kestrel-sovereign"]
    assert second == first
    assert call_count == 1


@pytest.mark.asyncio
async def test_github_repos_endpoint_returns_plain_slug_list(monkeypatch):
    app = FastAPI()
    app.include_router(github_endpoints.router)

    async def fake_discover(*, org=None, include_private=True, client=None):
        assert org == "KestrelSovereignAI"
        assert include_private is True
        return ["KestrelSovereignAI/kestrel-sovereign"]

    monkeypatch.setattr(github_endpoints, "discover_accessible_repos", fake_discover)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get(
            "/api/github/repos",
            params={"org": "KestrelSovereignAI", "include_private": "true"},
        )

    assert response.status_code == 200
    assert response.json() == ["KestrelSovereignAI/kestrel-sovereign"]


def _configure(monkeypatch, github_section):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")
    monkeypatch.setattr(
        github_endpoints, "load_section", lambda section: github_section, raising=False
    )


def _recording_handler(seen_urls):
    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json=[])

    return handler


OUTSIDE_THE_CONFIGURED_ORGS = [
    "other-org",
    "../user/repos#",
    "../users/octocat/repos#",
    "KestrelSovereignAI/../../user",
    "KestrelSovereignAI%2F..%2F..%2Fuser",
    "KestrelSovereignAI#",
    "KestrelSovereignAI?type=all",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("org", OUTSIDE_THE_CONFIGURED_ORGS)
async def test_the_server_token_lists_no_org_outside_the_configured_orgs(
    monkeypatch, org
):
    _configure(monkeypatch, {"orgs": ["KestrelSovereignAI"]})
    seen_urls = []

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(seen_urls))
    ) as client:
        with pytest.raises(github_endpoints.HTTPException) as refused:
            await github_endpoints.discover_accessible_repos(org=org, client=client)

    assert refused.value.status_code == 403
    assert seen_urls == []


@pytest.mark.asyncio
async def test_without_configured_orgs_only_the_default_org_may_be_named(monkeypatch):
    _configure(monkeypatch, {})
    seen_urls = []

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(seen_urls))
    ) as client:
        with pytest.raises(github_endpoints.HTTPException) as refused:
            await github_endpoints.discover_accessible_repos(org="other-org", client=client)
        await github_endpoints.discover_accessible_repos(client=client)

    assert refused.value.status_code == 403
    assert seen_urls == [
        "https://api.github.com/orgs/KestrelSovereignAI/repos?type=all&per_page=100&page=1"
    ]


@pytest.mark.asyncio
async def test_a_configured_org_named_in_any_case_is_listed_in_its_configured_spelling(
    monkeypatch,
):
    _configure(monkeypatch, {"orgs": ["KestrelSovereignAI", "OtherConfigured"]})
    seen_urls = []

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(seen_urls))
    ) as client:
        await github_endpoints.discover_accessible_repos(
            org="kestrelsovereignai", client=client
        )

    assert seen_urls == [
        "https://api.github.com/orgs/KestrelSovereignAI/repos?type=all&per_page=100&page=1"
    ]


@pytest.mark.asyncio
async def test_a_configured_org_name_stays_one_path_segment(monkeypatch):
    _configure(monkeypatch, {"orgs": ["odd#org"]})
    seen_urls = []

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(seen_urls))
    ) as client:
        await github_endpoints.discover_accessible_repos(client=client)

    assert seen_urls == [
        "https://api.github.com/orgs/odd%23org/repos?type=all&per_page=100&page=1"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("dot_segment", [".", ".."])
async def test_a_configured_dot_segment_org_is_refused_not_sent(monkeypatch, dot_segment):
    _configure(monkeypatch, {"orgs": ["KestrelSovereignAI", dot_segment]})
    seen_urls = []

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(seen_urls))
    ) as client:
        with pytest.raises(github_endpoints.HTTPException) as refused:
            await github_endpoints.discover_accessible_repos(client=client)

    assert refused.value.status_code == 500
    assert seen_urls == []


@pytest.mark.asyncio
async def test_the_repos_route_refuses_an_org_outside_the_configured_orgs(monkeypatch):
    _configure(monkeypatch, {"orgs": ["KestrelSovereignAI"]})
    seen_urls = []
    real_client = httpx.AsyncClient

    def upstream_client(*args, **kwargs):
        return real_client(transport=httpx.MockTransport(_recording_handler(seen_urls)))

    app = FastAPI()
    app.include_router(github_endpoints.router)
    async with real_client(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        monkeypatch.setattr(github_endpoints.httpx, "AsyncClient", upstream_client)
        refused = await client.get(
            "/api/github/repos", params={"org": "../users/octocat/repos#"}
        )
        allowed = await client.get(
            "/api/github/repos", params={"org": "KestrelSovereignAI"}
        )

    assert refused.status_code == 403
    assert allowed.status_code == 200
    assert seen_urls == [
        "https://api.github.com/orgs/KestrelSovereignAI/repos?type=all&per_page=100&page=1"
    ]


@pytest.mark.parametrize(
    "path,expected_slug",
    [
        ("repos/KestrelSovereignAI/kestrel-sovereign/issues", "KestrelSovereignAI/kestrel-sovereign"),
        ("repos/owner/repo", "owner/repo"),
        ("repos/owner/repo.io/issues", "owner/repo.io"),
        ("users/octocat/repos", None),
        ("orgs/KestrelSovereignAI/repos", None),
        ("repos/owner", None),
        ("repos/owner/repo/../../../user", None),
        ("repos/owner/repo/%2e%2e/%2e%2e/user", None),
        ("repos/owner/repo/%252e%252e/%252e%252e/user", None),
        ("repos/owner/repo/%2F..%2F..%2Fuser", None),
        # Backslashes are not path separators; re-encoding keeps them confined
        # to owner/repo, so this stays in scope rather than escaping.
        ("repos/owner/repo/%5cuser", "owner/repo"),
    ],
)
def test_repo_scoped_request_slug(path, expected_slug):
    result = github_endpoints._repo_scoped_request(path)
    if expected_slug is None:
        assert result is None
    else:
        assert result is not None
        assert result[0] == expected_slug


@pytest.mark.parametrize(
    "path,expected_upstream",
    [
        # Spaces in a file path are decoded by FastAPI then re-encoded for upstream.
        ("repos/o/r/contents/docs/My File.md", "repos/o/r/contents/docs/My%20File.md"),
        # `@` and `+` in a ref survive (still confined to o/r).
        ("repos/o/r/commits/feature@1.0+build", "repos/o/r/commits/feature%401.0%2Bbuild"),
        # Already-safe path is forwarded unchanged.
        ("repos/o/r/issues", "repos/o/r/issues"),
    ],
)
def test_repo_scoped_request_rebuilds_safe_upstream(path, expected_upstream):
    result = github_endpoints._repo_scoped_request(path)
    assert result is not None
    assert result[1] == expected_upstream


def _scoped_proxy_app(monkeypatch, *, handler, config):
    """Build a FastAPI app whose proxy uses a mock-backed shared client."""
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test")
    monkeypatch.setattr(
        github_endpoints,
        "load_section",
        lambda section: config,
        raising=False,
    )
    app = FastAPI()
    app.include_router(github_endpoints.router)
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return app


_ORG_REPOS = [
    {"full_name": "KestrelSovereignAI/kestrel-sovereign"},
    {"full_name": "KestrelSovereignAI/private-scratch"},
]


@pytest.mark.asyncio
async def test_proxy_forwards_allowed_repo_path(monkeypatch):
    forwarded = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/orgs/" in url:
            return httpx.Response(200, json=_ORG_REPOS)
        forwarded.append(url)
        assert request.headers["Authorization"] == "token ghp_test"
        return httpx.Response(200, json=[{"number": 1, "title": "hello"}])

    app = _scoped_proxy_app(
        monkeypatch,
        handler=handler,
        config={"orgs": ["KestrelSovereignAI"], "exclude_repos": ["KestrelSovereignAI/private-scratch"]},
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get(
            "/api/github/repos/KestrelSovereignAI/kestrel-sovereign/issues",
            params={"state": "open"},
        )

    assert response.status_code == 200
    assert response.json() == [{"number": 1, "title": "hello"}]
    assert forwarded == [
        "https://api.github.com/repos/KestrelSovereignAI/kestrel-sovereign/issues?state=open"
    ]
    await app.state.http_client.aclose()


@pytest.mark.asyncio
async def test_proxy_rejects_excluded_repo(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if "/orgs/" in str(request.url):
            return httpx.Response(200, json=_ORG_REPOS)
        raise AssertionError("excluded repo must not be proxied to GitHub")

    app = _scoped_proxy_app(
        monkeypatch,
        handler=handler,
        config={"orgs": ["KestrelSovereignAI"], "exclude_repos": ["KestrelSovereignAI/private-scratch"]},
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get(
            "/api/github/repos/KestrelSovereignAI/private-scratch/issues"
        )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "github_repository_out_of_scope"
    assert "outside the configured GitHub scope" in response.json()["error"]["message"]
    await app.state.http_client.aclose()


@pytest.mark.asyncio
async def test_proxy_rejects_repo_not_in_scope(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if "/orgs/" in str(request.url):
            return httpx.Response(200, json=_ORG_REPOS)
        raise AssertionError("out-of-scope repo must not be proxied to GitHub")

    app = _scoped_proxy_app(
        monkeypatch,
        handler=handler,
        config={"orgs": ["KestrelSovereignAI"]},
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get("/api/github/repos/someoneelse/secret/issues")

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "github_repository_out_of_scope"
    assert "outside the configured GitHub scope" in response.json()["error"]["message"]
    await app.state.http_client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        "users/octocat/repos",
        "orgs/KestrelSovereignAI/repos",
        "search/issues",
        "user",
        "repos/KestrelSovereignAI",
        # Dot-segment traversal: httpx would normalize this to /user.
        "repos/KestrelSovereignAI/kestrel-sovereign/../../../user",
        "repos/KestrelSovereignAI/kestrel-sovereign/%2e%2e/%2e%2e/user",
        # Double-encoded — Starlette decodes once, leaving %2e%2e segments.
        "repos/KestrelSovereignAI/kestrel-sovereign/%252e%252e/%252e%252e/user",
    ],
)
async def test_proxy_rejects_non_repo_scoped_paths(monkeypatch, path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("non-repo path must never reach GitHub")

    app = _scoped_proxy_app(
        monkeypatch,
        handler=handler,
        config={"orgs": ["KestrelSovereignAI"]},
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get(f"/api/github/{path}")

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "github_proxy_scope_required"
    assert "repos/{owner}/{repo}" in response.json()["error"]["message"]
    await app.state.http_client.aclose()


@pytest.mark.asyncio
async def test_proxy_requires_token(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_PAT", raising=False)
    monkeypatch.setattr(
        github_endpoints, "_github_token", lambda: None, raising=False
    )
    app = FastAPI()
    app.include_router(github_endpoints.router)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get(
            "/api/github/repos/KestrelSovereignAI/kestrel-sovereign/issues"
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "github_not_configured"
    assert response.json()["error"]["correlation_id"] == response.headers[
        "X-Correlation-ID"
    ]


@pytest.mark.asyncio
async def test_proxy_intentionally_preserves_upstream_github_error(monkeypatch):
    upstream_error = {
        "message": "Not Found",
        "documentation_url": "https://docs.github.com/rest",
        "status": "404",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if "/orgs/" in str(request.url):
            return httpx.Response(200, json=_ORG_REPOS)
        return httpx.Response(404, json=upstream_error)

    app = _scoped_proxy_app(
        monkeypatch,
        handler=handler,
        config={"orgs": ["KestrelSovereignAI"]},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get(
            "/api/github/repos/KestrelSovereignAI/kestrel-sovereign/issues/999999"
        )

    assert response.status_code == 404
    assert response.json() == upstream_error
    await app.state.http_client.aclose()


@pytest.mark.asyncio
async def test_proxy_transport_failure_uses_sanitized_canonical_error(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if "/orgs/" in str(request.url):
            return httpx.Response(200, json=_ORG_REPOS)
        raise httpx.ConnectError(
            "private upstream credential and socket details",
            request=request,
        )

    app = _scoped_proxy_app(
        monkeypatch,
        handler=handler,
        config={"orgs": ["KestrelSovereignAI"]},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get(
            "/api/github/repos/KestrelSovereignAI/kestrel-sovereign/issues"
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "github_upstream_unavailable"
    assert "credential" not in response.text
    assert response.json()["error"]["correlation_id"] == response.headers[
        "X-Correlation-ID"
    ]
    await app.state.http_client.aclose()
