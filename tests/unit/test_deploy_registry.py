"""Tests for ``kestrel_sovereign.features.deploy.registry`` (#4412 L2).

The release digest is the one the registry reports for the pushed tag,
read back over the registry HTTP API (au-4412-1 C1). These tests drive
:func:`read_registry_digest` through ``httpx.MockTransport`` and core's
:meth:`ImageRegistry.push_image` through a fake backend.
"""

from __future__ import annotations

import hashlib
import json
from typing import Callable, List

import httpx
import pytest

from kestrel_sovereign.features.deploy.contract import ImageDigestRef, InexactIdentityError
from kestrel_sovereign.features.deploy.registry import (
    ImageRegistry,
    RegistryCredentials,
    RegistryError,
    new_registry_client,
    read_registry_digest,
)

REPOSITORY = "gcr.io/test-project/kestrel"
CREDENTIALS = RegistryCredentials("oauth2accesstoken", "short-lived-token")
INDEX = "application/vnd.oci.image.index.v1+json"
MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"
BODY = json.dumps({"schemaVersion": 2, "manifests": []}).encode()
GOOD_DIGEST = "sha256:" + hashlib.sha256(BODY).hexdigest()
BEARER = (
    'Bearer realm="https://gcr.io/v2/token",service="gcr.io",'
    'scope="repository:test-project/kestrel:pull"'
)


def _manifest(media_type: str = INDEX, *, digest: str | None = GOOD_DIGEST, body: bytes = BODY):
    headers = {"Content-Type": media_type}
    if digest is not None:
        headers["Docker-Content-Digest"] = digest
    return httpx.Response(200, headers=headers, content=body)


def _client(handler: Callable[[httpx.Request], httpx.Response], seen: List[httpx.Request]):
    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    return httpx.Client(transport=httpx.MockTransport(record), follow_redirects=False)


def _bearer_registry(manifest: httpx.Response, *, token_response: httpx.Response | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/token":
            return token_response or httpx.Response(200, json={"token": "pull-token"})
        if request.headers.get("Authorization") == "Bearer pull-token":
            return manifest
        return httpx.Response(401, headers={"WWW-Authenticate": BEARER})

    return handler


def _read(handler, seen, *, require_index=True, repository=REPOSITORY, tag="v1.2.3"):
    return read_registry_digest(
        repository, tag, CREDENTIALS, require_index=require_index, client=_client(handler, seen)
    )


# ---------------------------------------------------------------------------
# The happy paths
# ---------------------------------------------------------------------------


def test_bearer_flow_returns_the_reported_index_digest():
    seen: List[httpx.Request] = []
    image = _read(_bearer_registry(_manifest()), seen)

    assert image == ImageDigestRef(REPOSITORY, GOOD_DIGEST)
    first, token, manifest = seen
    assert str(first.url) == "https://gcr.io/v2/test-project/kestrel/manifests/v1.2.3"
    assert INDEX in first.headers["Accept"]
    assert token.url.host == "gcr.io"
    assert token.url.params["scope"] == "repository:test-project/kestrel:pull"
    assert token.url.params["service"] == "gcr.io"
    # The basic credentials go to the token endpoint only.
    assert token.headers["Authorization"].startswith("Basic ")
    assert manifest.headers["Authorization"] == "Bearer pull-token"


def test_access_token_field_is_accepted():
    seen: List[httpx.Request] = []
    handler = _bearer_registry(
        _manifest(), token_response=httpx.Response(200, json={"access_token": "pull-token"})
    )
    assert _read(handler, seen).digest == GOOD_DIGEST


def test_basic_challenge_retries_with_basic_auth():
    seen: List[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "Authorization" in request.headers:
            return _manifest()
        return httpx.Response(401, headers={"WWW-Authenticate": 'Basic realm="registry"'})

    assert _read(handler, seen).digest == GOOD_DIGEST
    assert seen[1].headers["Authorization"].startswith("Basic ")


def test_anonymous_registry_needs_no_token():
    seen: List[httpx.Request] = []
    assert _read(lambda request: _manifest(), seen).digest == GOOD_DIGEST
    assert len(seen) == 1


def test_single_platform_manifest_is_fine_when_no_index_is_required():
    seen: List[httpx.Request] = []
    image = _read(lambda r: _manifest(MANIFEST), seen, require_index=False)
    assert image.digest == GOOD_DIGEST


def test_media_type_parameters_are_ignored():
    seen: List[httpx.Request] = []
    image = _read(lambda r: _manifest(INDEX + "; charset=utf-8"), seen)
    assert image.digest == GOOD_DIGEST


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "realm",
    [
        "https://attacker.example/token",
        "http://gcr.io/v2/token",
        "https://gcr.io.attacker.example/token",
        "",
    ],
)
def test_token_endpoint_on_another_host_never_receives_credentials(realm):
    seen: List[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, headers={"WWW-Authenticate": f'Bearer realm="{realm}"'})

    with pytest.raises(RegistryError, match="refusing to send credentials"):
        _read(handler, seen)
    assert len(seen) == 1
    assert "Authorization" not in seen[0].headers


def test_digest_that_does_not_match_the_manifest_is_refused():
    seen: List[httpx.Request] = []
    forged = "sha256:" + "0" * 64
    with pytest.raises(RegistryError, match="hashes to"):
        _read(lambda r: _manifest(digest=forged), seen)


def test_missing_digest_header_is_refused():
    seen: List[httpx.Request] = []
    with pytest.raises(RegistryError, match="no Docker-Content-Digest"):
        _read(lambda r: _manifest(digest=None), seen)


def test_single_platform_manifest_is_refused_when_an_index_is_required():
    seen: List[httpx.Request] = []
    with pytest.raises(RegistryError, match="single-platform manifest"):
        _read(lambda r: _manifest(MANIFEST), seen, require_index=True)


@pytest.mark.parametrize("media_type", ["application/json", ""])
def test_non_image_media_type_is_refused(media_type):
    seen: List[httpx.Request] = []
    with pytest.raises(RegistryError, match="not a container image"):
        _read(lambda r: _manifest(media_type), seen, require_index=False)


def test_missing_manifest_is_refused():
    seen: List[httpx.Request] = []
    with pytest.raises(RegistryError, match="has no manifest for gcr.io/test-project/kestrel:v1.2.3"):
        _read(lambda r: httpx.Response(404), seen)


def test_server_error_is_refused():
    seen: List[httpx.Request] = []
    with pytest.raises(RegistryError, match="answered HTTP 500"):
        _read(lambda r: httpx.Response(500), seen)


def test_redirect_is_not_followed():
    seen: List[httpx.Request] = []
    redirect = httpx.Response(307, headers={"Location": "https://elsewhere.example/blob"})
    with pytest.raises(RegistryError, match="answered HTTP 307"):
        _read(lambda r: redirect, seen)
    assert len(seen) == 1


def test_unsupported_auth_scheme_is_refused():
    seen: List[httpx.Request] = []
    with pytest.raises(RegistryError, match="unsupported authentication 'negotiate'"):
        _read(lambda r: httpx.Response(401, headers={"WWW-Authenticate": "Negotiate"}), seen)


@pytest.mark.parametrize(
    "token_response, message",
    [
        (httpx.Response(403), r"refused a pull token .*HTTP 403"),
        (httpx.Response(200, content=b"<html>"), "non-JSON"),
        (httpx.Response(200, json={"nothing": "here"}), "without a token"),
        (httpx.Response(200, json=["token"]), "without a token"),
        (httpx.Response(200, json={"token": ""}), "without a token"),
    ],
)
def test_bad_token_answer_is_refused(token_response, message):
    seen: List[httpx.Request] = []
    with pytest.raises(RegistryError, match=message):
        _read(_bearer_registry(_manifest(), token_response=token_response), seen)


def test_transport_failure_is_a_registry_error():
    seen: List[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(RegistryError, match="could not read gcr.io/test-project/kestrel:v1.2.3"):
        _read(handler, seen)


@pytest.mark.parametrize("tag", ["latest", "current", ""])
def test_alias_tag_is_refused_before_any_request(tag):
    seen: List[httpx.Request] = []
    with pytest.raises(InexactIdentityError):
        _read(lambda r: _manifest(), seen, tag=tag)
    assert seen == []


@pytest.mark.parametrize("repository", ["kestrel", "gcr.io", "gcr.io/Upper/kestrel"])
def test_invalid_repository_is_refused_before_any_request(repository):
    seen: List[httpx.Request] = []
    with pytest.raises(InexactIdentityError):
        _read(lambda r: _manifest(), seen, repository=repository)
    assert seen == []


def test_registry_client_does_not_follow_redirects_and_is_bounded():
    client = new_registry_client()
    try:
        assert client.follow_redirects is False
        assert client.timeout.read == 30.0
    finally:
        client.close()


def test_credentials_password_is_not_in_repr():
    assert "short-lived-token" not in repr(CREDENTIALS)


# ---------------------------------------------------------------------------
# ImageRegistry.push_image: core's order of operations
# ---------------------------------------------------------------------------


class _Backend(ImageRegistry):
    def __init__(self, *, auth_error=None):
        self.events: List[tuple] = []
        self.auth_error = auth_error

    def image_repository(self, profile, image_name):
        return f"gcr.io/test-project/{image_name}"

    def registry_credentials(self, profile, repository):
        self.events.append(("credentials", repository))
        return CREDENTIALS

    def authenticate_push(self, profile, repository, runner):
        self.events.append(("auth", repository, runner))
        if self.auth_error is not None:
            raise self.auth_error


@pytest.fixture
def anonymous_registry(monkeypatch):
    """Route core's read-back through a mock transport."""
    seen: List[httpx.Request] = []
    monkeypatch.setattr(
        "kestrel_sovereign.features.deploy.registry.new_registry_client",
        lambda: _client(lambda r: _manifest(), seen),
    )
    return seen


def test_push_image_authenticates_pushes_then_reads_back(anonymous_registry):
    backend = _Backend()
    runner = object()

    def push(ref: str) -> None:
        backend.events.append(("push", ref))

    image = backend.push_image(None, "kestrel", "v1.2.3", push, runner=runner, require_index=True)

    assert backend.events == [
        ("auth", "gcr.io/test-project/kestrel", runner),
        ("push", "gcr.io/test-project/kestrel:v1.2.3"),
        ("credentials", "gcr.io/test-project/kestrel"),
    ]
    assert image == ImageDigestRef("gcr.io/test-project/kestrel", GOOD_DIGEST)
    assert str(anonymous_registry[0].url).endswith("/kestrel/manifests/v1.2.3")


def test_failed_push_reads_nothing_back(anonymous_registry):
    backend = _Backend()

    def push(ref: str) -> None:
        raise RuntimeError("docker push failed")

    with pytest.raises(RuntimeError):
        backend.push_image(None, "kestrel", "v1.2.3", push, runner=None, require_index=True)
    assert anonymous_registry == []


def test_failed_authentication_pushes_nothing(anonymous_registry):
    backend = _Backend(auth_error=RegistryError("no az login"))
    pushed: List[str] = []
    with pytest.raises(RegistryError, match="no az login"):
        backend.push_image(None, "kestrel", "v1.2.3", pushed.append, runner=None,
                           require_index=True)
    assert pushed == []


def test_push_image_refuses_an_alias_tag_before_authenticating(anonymous_registry):
    backend = _Backend()
    with pytest.raises(InexactIdentityError):
        backend.push_image(None, "kestrel", "latest", lambda ref: None, runner=None,
                           require_index=True)
    assert backend.events == []


def test_image_digest_reads_the_tag_without_pushing(anonymous_registry):
    backend = _Backend()
    image = backend.image_digest(None, "kestrel", "v1.2.3")
    assert image.digest == GOOD_DIGEST
    assert [e[0] for e in backend.events] == ["credentials"]
