"""GitHub API proxy and repository discovery endpoints."""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from kestrel_sovereign.api_errors import api_error_response
from kestrel_sovereign.config import load_section

router = APIRouter(tags=["github"])

_CACHE_TTL_SECONDS = 300
_repo_cache: dict[tuple[Any, ...], tuple[float, list[str]]] = {}

# GitHub owner/repo segment grammar. The scope-defining segments must match
# this exactly; arbitrary characters here would let traversal or alternate
# separators slip into the part of the path that decides the repo scope.
_REPO_SEGMENT_RE = re.compile(r"[A-Za-z0-9._-]+")


def clear_repo_cache() -> None:
    """Clear the in-process GitHub repo discovery cache."""
    _repo_cache.clear()


def _github_token() -> str | None:
    token = (
        os.environ.get("GITHUB_TOKEN")
        or os.environ.get("GH_TOKEN")
        or os.environ.get("GITHUB_PAT")
    )
    if token:
        return token.strip().strip('"').strip("'")

    for env_path in (Path.cwd() / ".env",):
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() in {"GITHUB_TOKEN", "GH_TOKEN", "GITHUB_PAT"}:
                return value.strip().strip('"').strip("'")
    return None


def _list_config(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _github_config() -> dict[str, Any]:
    config = load_section("github")
    return config if isinstance(config, dict) else {}


# The org repository discovery lists when ``[github].orgs`` is not set.
_DEFAULT_ORGS = ("KestrelSovereignAI",)


def _configured_orgs(config: dict[str, Any]) -> list[str]:
    """Return the orgs repository discovery may list with the server token.

    This is ``[github].orgs``, or ``_DEFAULT_ORGS`` when that is not set. It
    bounds both the default listing and any org a caller names.

    Each name is percent-encoded into the URL, which keeps every name but
    ``.`` and ``..`` one path segment: ``quote`` leaves those two as they
    are, and httpx drops them as dot segments. They are refused as a
    configuration error rather than sent.
    """
    orgs = _list_config(config.get("orgs")) or list(_DEFAULT_ORGS)
    for name in orgs:
        if name in {".", ".."}:
            raise HTTPException(
                status_code=500,
                detail="[github].orgs contains a name that is not a single path segment",
            )
    return orgs


def _allowed_org(org: str, allowed: list[str]) -> str:
    """Return the configured spelling of a caller-named org, or refuse it.

    GitHub org names are case-insensitive, so the match is too. Anything
    else is refused before a request is built, because the server token
    would otherwise list whatever the caller names, or follow a path the
    value smuggles in.
    """
    if _REPO_SEGMENT_RE.fullmatch(org):
        for name in allowed:
            if name.casefold() == org.casefold():
                return name
    raise HTTPException(
        status_code=403,
        detail="The requested organization is not in [github].orgs",
    )


def _repo_slug(repo: dict[str, Any]) -> str | None:
    full_name = repo.get("full_name")
    if isinstance(full_name, str) and "/" in full_name:
        return full_name

    owner = repo.get("owner")
    owner_login = owner.get("login") if isinstance(owner, dict) else None
    name = repo.get("name")
    if isinstance(owner_login, str) and isinstance(name, str):
        return f"{owner_login}/{name}"
    return None


def _cache_key(
    *,
    token: str,
    orgs: list[str],
    include_private: bool,
    include_repos: list[str],
    exclude_repos: list[str],
) -> tuple[Any, ...]:
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    return (
        token_hash,
        tuple(sorted(orgs)),
        include_private,
        tuple(sorted(include_repos)),
        tuple(sorted(exclude_repos)),
    )


async def _get_json(client: httpx.AsyncClient, url: str, token: str) -> Any:
    response = await client.get(
        url,
        headers={
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "kestrel-host",
        },
        timeout=httpx.Timeout(connect=5.0, read=15.0, write=5.0, pool=5.0),
    )
    response.raise_for_status()
    return response.json()


async def _list_org_repos(
    client: httpx.AsyncClient,
    *,
    org: str,
    token: str,
    include_private: bool,
) -> list[str]:
    repo_type = "all" if include_private else "public"
    page = 1
    repos: list[str] = []
    while True:
        data = await _get_json(
            client,
            f"https://api.github.com/orgs/{quote(org, safe='')}/repos"
            f"?type={repo_type}&per_page=100&page={page}",
            token,
        )
        if not isinstance(data, list):
            raise HTTPException(
                status_code=502,
                detail="GitHub returned an unexpected repository list",
            )
        if not data:
            break
        for repo in data:
            if isinstance(repo, dict):
                slug = _repo_slug(repo)
                if slug:
                    repos.append(slug)
        if len(data) < 100:
            break
        page += 1
    return repos


async def discover_accessible_repos(
    *,
    org: str | None = None,
    include_private: bool = True,
    client: httpx.AsyncClient | None = None,
) -> list[str]:
    """Discover GitHub repositories visible to the configured server token.

    ``org`` narrows the listing to one of the configured orgs; an org outside
    them is refused with 403 before any request is made.
    """
    token = _github_token()
    if not token:
        raise HTTPException(status_code=503, detail="No GITHUB_TOKEN configured")

    config = _github_config()
    allowed_orgs = _configured_orgs(config)
    orgs = [_allowed_org(org, allowed_orgs)] if org else allowed_orgs

    include_repos = _list_config(config.get("include_repos"))
    exclude_repos = set(_list_config(config.get("exclude_repos")))
    key = _cache_key(
        token=token,
        orgs=orgs,
        include_private=include_private,
        include_repos=include_repos,
        exclude_repos=sorted(exclude_repos),
    )

    now = time.monotonic()
    cached = _repo_cache.get(key)
    if cached and now - cached[0] < _CACHE_TTL_SECONDS:
        return list(cached[1])

    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient()

    try:
        discovered: list[str] = []
        for org_name in orgs:
            discovered.extend(
                await _list_org_repos(
                    client,
                    org=org_name,
                    token=token,
                    include_private=include_private,
                )
            )

        repos = sorted(
            {
                repo
                for repo in [*discovered, *include_repos]
                if repo and repo not in exclude_repos
            },
            key=str.lower,
        )
        _repo_cache[key] = (now, repos)
        return list(repos)
    finally:
        if owns_client:
            await client.aclose()


@router.get("/api/github/repos")
async def github_repos(
    org: str | None = Query(default=None),
    include_private: bool = Query(default=True),
):
    """Return repo slugs visible to the server-side GitHub token."""
    return await discover_accessible_repos(org=org, include_private=include_private)


def _repo_scoped_request(path: str) -> tuple[str, str] | None:
    """Validate a repo-scoped GitHub API path and return ``(slug, upstream)``.

    Only ``repos/{owner}/{repo}[/...]`` paths are repo-scoped. Every other
    shape — ``orgs/...``, ``users/...``, ``search/...``, ``gists/...``,
    ``user/...`` and so on — is an organization/user/global endpoint that the
    server token must not reach through this proxy; those return ``None``.

    The path is fully percent-decoded first (defeating single/double/n-times
    encoded ``..`` and ``/`` traversal), any dot or empty segment is rejected,
    and the upstream path is then *rebuilt* by re-encoding the validated
    segments. Forwarding this normalized path — instead of the raw, attacker
    controlled one — means httpx/GitHub cannot normalize it back into a global
    endpoint that escapes the repo scope. Arbitrary in-repo content (file
    paths with spaces, refs containing ``@``/``+``) still passes through.

    Returns ``(owner/repo, upstream_path)`` or ``None`` if not repo-scoped.
    """
    # Fully decode so encoded traversal (`%2e%2e`, `%252e%252e`, `%2f`) is
    # collapsed to its literal form before we inspect segments.
    decoded = path
    for _ in range(5):
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt

    segments = decoded.split("/")
    # No traversal and no empty segments (which imply `//` or stray slashes
    # that httpx would also normalize away).
    if any(segment in {"", ".", ".."} for segment in segments):
        return None
    if len(segments) < 3 or segments[0] != "repos":
        return None

    owner, repo = segments[1], segments[2]
    if not _REPO_SEGMENT_RE.fullmatch(owner) or not _REPO_SEGMENT_RE.fullmatch(repo):
        return None

    upstream = "/".join(quote(segment, safe="") for segment in segments)
    return f"{owner}/{repo}", upstream


@router.get("/api/github/{path:path}")
async def github_proxy(path: str, request: Request):
    """Proxy repo-scoped GitHub API requests using the server-side token.

    The proxy is constrained to the same resolved repository set as
    ``/api/github/repos`` (configured ``[github]`` orgs/include_repos minus
    exclude_repos). Non-repo paths and repositories outside that scope are
    rejected so an authenticated caller cannot amplify the host token beyond
    the intended discovery surface.
    """
    token = _github_token()
    if not token:
        return api_error_response(
            status_code=503,
            code="github_not_configured",
            message="No GITHUB_TOKEN configured",
        )

    scoped = _repo_scoped_request(path)
    if scoped is None:
        return api_error_response(
            status_code=403,
            code="github_proxy_scope_required",
            message=(
                "Only repos/{owner}/{repo} paths are permitted via this "
                "proxy; organization, user, and global endpoints are blocked"
            ),
        )
    slug, upstream = scoped

    gh_url = f"https://api.github.com/{upstream}"
    if request.url.query:
        gh_url += f"?{request.url.query}"

    client = getattr(request.app.state, "http_client", None)
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient()

    try:
        # Resolve the allowlist with the same logic as /api/github/repos and
        # require the requested repo to be in it before proxying.
        allowed = await discover_accessible_repos(client=client)
        if slug.lower() not in {repo.lower() for repo in allowed}:
            return api_error_response(
                status_code=403,
                code="github_repository_out_of_scope",
                message=(
                    f"Repository '{slug}' is outside the configured GitHub "
                    "scope"
                ),
            )

        response = await client.get(
            gh_url,
            headers={
                "Authorization": f"token {token}",
                "Accept": "application/vnd.github.v3+json",
                "User-Agent": "kestrel-host",
            },
            timeout=httpx.Timeout(connect=5.0, read=15.0, write=5.0, pool=5.0),
        )
        # This endpoint intentionally preserves GitHub's JSON and status for an
        # HTTP response received from GitHub.  Locally-authored validation and
        # transport failures use Kestrel's canonical envelope above/below.
        return JSONResponse(content=response.json(), status_code=response.status_code)
    except HTTPException:
        # Discovery raises controlled HTTP errors; let the application's
        # canonical HTTPException handler preserve their status and detail.
        raise
    except httpx.HTTPError:
        return api_error_response(
            status_code=502,
            code="github_upstream_unavailable",
            message="GitHub request failed.",
        )
    except ValueError:
        return api_error_response(
            status_code=502,
            code="github_invalid_response",
            message="GitHub returned an invalid JSON response.",
        )
    finally:
        if owns_client:
            await client.aclose()
