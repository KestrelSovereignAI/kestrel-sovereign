"""The image-registry half of the release contract (#4412 item 1, rv-4412-1).

Core owns :meth:`ImageRegistry.push_image`: a release image is pushed under
one concrete tag, and what the release records is the digest the registry
reports for that tag, read back from the registry itself. It is never a
digest computed locally and never one parsed from log output. For a
multi-platform push that is the digest of the image index (manifest list),
not of any one platform's manifest (au-4412-1 C1).

A backend owns three things: which repository its images push to, how
``docker push`` is authenticated to it, and the credentials the read-back
presents. :func:`read_registry_digest` speaks the registry HTTP API
(OCI distribution, Docker token auth) once for every backend.
"""

from __future__ import annotations

import hashlib
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional
from urllib.parse import urlsplit

import httpx

from .contract import ImageDigestRef, require_image_repository, require_release_tag
from .models import DeployManagerError

if TYPE_CHECKING:
    from .models import DeploymentProfile

logger = logging.getLogger(__name__)

__all__ = [
    "INDEX_MEDIA_TYPES",
    "MANIFEST_MEDIA_TYPES",
    "REGISTRY_TIMEOUT_SECONDS",
    "ImageRegistry",
    "RegistryCredentials",
    "RegistryError",
    "Runner",
    "new_registry_client",
    "read_registry_digest",
]

#: Media types of an image index: what a multi-platform push produces.
INDEX_MEDIA_TYPES = frozenset(
    {
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
    }
)
#: Every manifest media type a release image may resolve to.
MANIFEST_MEDIA_TYPES = INDEX_MEDIA_TYPES | frozenset(
    {
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    }
)
#: How long one registry HTTP request may take, in seconds.
REGISTRY_TIMEOUT_SECONDS = 30.0

_ACCEPT = ", ".join(sorted(MANIFEST_MEDIA_TYPES))
_CHALLENGE_PARAM = re.compile(r'(\w+)="([^"]*)"')

#: Runs one command: ``runner(argv, *, input=None, cwd=None)`` returns an
#: object with ``returncode``. ``input`` is written to the command's stdin.
Runner = Callable[..., Any]


class RegistryError(DeployManagerError):
    """A registry refused a request, or reported something a release cannot use."""


@dataclass(frozen=True)
class RegistryCredentials:
    """What the registry's token endpoint accepts as basic auth.

    The password is a short-lived token (an OAuth access token, an ACR
    refresh token), never a long-lived key. It is kept out of ``repr``.
    """

    username: str
    password: str = field(repr=False)


def _split(repository: str) -> tuple[str, str]:
    host, _, path = require_image_repository(repository).partition("/")
    return host, path


def _challenge(header: str) -> tuple[str, Dict[str, str]]:
    scheme, _, params = header.strip().partition(" ")
    return scheme.lower(), dict(_CHALLENGE_PARAM.findall(params))


def _bearer_token(
    client: httpx.Client,
    host: str,
    path: str,
    params: Dict[str, str],
    credentials: RegistryCredentials,
) -> str:
    realm = params.get("realm", "")
    parts = urlsplit(realm)
    # The basic credentials go only to the registry the image lives in. A
    # challenge that names another host would collect them.
    if parts.scheme != "https" or parts.hostname != host.split(":", 1)[0]:
        raise RegistryError(
            f"registry {host} named token endpoint {realm!r}; refusing to send "
            f"credentials anywhere but https://{host}"
        )
    query = {"scope": params.get("scope") or f"repository:{path}:pull"}
    if params.get("service"):
        query["service"] = params["service"]
    response = client.get(realm, params=query, auth=(credentials.username, credentials.password))
    if response.status_code != 200:
        raise RegistryError(
            f"registry {host} refused a pull token for {path} (HTTP {response.status_code})"
        )
    try:
        body = response.json()
    except ValueError as error:
        raise RegistryError(f"registry {host} answered its token request with non-JSON") from error
    token = (body.get("token") or body.get("access_token")) if isinstance(body, dict) else None
    if not isinstance(token, str) or not token:
        raise RegistryError(f"registry {host} answered its token request without a token")
    return token


def new_registry_client() -> httpx.Client:
    """A client for registry HTTP calls: bounded timeout, redirects not followed."""
    return httpx.Client(timeout=REGISTRY_TIMEOUT_SECONDS, follow_redirects=False)


def read_registry_digest(
    repository: str,
    tag: str,
    credentials: RegistryCredentials,
    *,
    require_index: bool,
    client: Optional[httpx.Client] = None,
) -> ImageDigestRef:
    """Read the digest the registry reports for ``repository:tag``.

    The manifest is fetched from the registry's HTTP API. Its
    ``Docker-Content-Digest`` must be present and must equal the sha256 of
    the manifest the registry returned, so a proxy that rewrote either is
    caught.

    Args:
        require_index: The push was multi-platform, so the tag must resolve
            to an image index; a single-platform manifest there means the
            tag names some other push.
        client: An ``httpx.Client`` to send through; a new one is made and
            closed otherwise.

    Raises:
        RegistryError: the registry refused, answered without a digest or
            with a digest that does not match its manifest, or the manifest
            is not of a release media type (or not an index when one is
            required).
    """
    tag = require_release_tag(tag)
    host, path = _split(repository)
    url = f"https://{host}/v2/{path}/manifests/{tag}"
    headers = {"Accept": _ACCEPT}
    own = client is None
    http = new_registry_client() if own else client
    try:
        response = http.get(url, headers=headers)
        if response.status_code == 401:
            scheme, params = _challenge(response.headers.get("WWW-Authenticate", ""))
            if scheme == "bearer":
                token = _bearer_token(http, host, path, params, credentials)
                response = http.get(url, headers={**headers, "Authorization": f"Bearer {token}"})
            elif scheme == "basic":
                response = http.get(
                    url, headers=headers, auth=(credentials.username, credentials.password)
                )
            else:
                raise RegistryError(
                    f"registry {host} asked for unsupported authentication {scheme!r}"
                )
        if response.status_code == 404:
            raise RegistryError(f"registry {host} has no manifest for {repository}:{tag}")
        if response.status_code != 200:
            raise RegistryError(
                f"registry {host} answered HTTP {response.status_code} for {repository}:{tag}"
            )
        digest = response.headers.get("Docker-Content-Digest", "")
        media_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip()
        body = response.content
    except httpx.HTTPError as error:
        raise RegistryError(
            f"could not read {repository}:{tag} from registry {host}: {error}"
        ) from error
    finally:
        if own:
            http.close()

    if not digest:
        raise RegistryError(
            f"registry {host} reported no Docker-Content-Digest for {repository}:{tag}"
        )
    computed = "sha256:" + hashlib.sha256(body).hexdigest()
    if digest != computed:
        raise RegistryError(
            f"registry {host} reported digest {digest} for {repository}:{tag}, "
            f"but the manifest it returned hashes to {computed}"
        )
    if media_type not in MANIFEST_MEDIA_TYPES:
        raise RegistryError(
            f"{repository}:{tag} is a {media_type or 'untyped'} manifest, not a container image"
        )
    if require_index and media_type not in INDEX_MEDIA_TYPES:
        raise RegistryError(
            f"{repository}:{tag} resolves to a single-platform manifest ({media_type}), "
            "but this build pushed a multi-platform index; the tag names another push"
        )
    image = ImageDigestRef(repository, digest)
    logger.info("Registry reports %s for %s:%s", image, repository, tag)
    return image


class ImageRegistry(ABC):
    """The registry a backend's release images live in (#4412 item 1).

    A backend implements the three abstract methods; the two concrete ones
    are core's and are not overridden. A backend that inherits this class
    declares :attr:`~.contract.ContractOperation.PUSH_IMAGE`.
    """

    @abstractmethod
    def image_repository(
        self, profile: Optional["DeploymentProfile"], image_name: str
    ) -> str:
        """The repository ``image_name`` pushes to for ``profile``.

        ``profile`` is None for a build that no profile scopes; a backend
        that cannot name a registry without one refuses by name.
        """

    @abstractmethod
    def registry_credentials(
        self, profile: Optional["DeploymentProfile"], repository: str
    ) -> RegistryCredentials:
        """Short-lived credentials the registry of ``repository`` accepts."""

    @abstractmethod
    def authenticate_push(
        self, profile: Optional["DeploymentProfile"], repository: str, runner: Runner
    ) -> None:
        """Make ``docker push`` to ``repository`` authenticated, or refuse by name.

        No credential may reach the build itself: not through env, build
        args, BuildKit secrets or SSH (rv-4412-1 item 1).
        """

    def image_digest(
        self,
        profile: Optional["DeploymentProfile"],
        image_name: str,
        tag: str,
        *,
        require_index: bool = False,
    ) -> ImageDigestRef:
        """The digest the registry reports for ``image_name:tag``."""
        tag = require_release_tag(tag)
        repository = require_image_repository(self.image_repository(profile, image_name))
        return read_registry_digest(
            repository,
            tag,
            self.registry_credentials(profile, repository),
            require_index=require_index,
        )

    def push_image(
        self,
        profile: Optional["DeploymentProfile"],
        image_name: str,
        tag: str,
        push: Callable[[str], None],
        *,
        runner: Runner,
        require_index: bool,
    ) -> ImageDigestRef:
        """Push ``image_name:tag`` and return the digest the registry reports.

        ``push`` is called with the full ``repository:tag`` reference once
        the push is authenticated; it builds and pushes the image, or
        raises. The digest is then read back from the registry.
        """
        tag = require_release_tag(tag)
        repository = require_image_repository(self.image_repository(profile, image_name))
        self.authenticate_push(profile, repository, runner)
        push(f"{repository}:{tag}")
        return self.image_digest(profile, image_name, tag, require_index=require_index)
