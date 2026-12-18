"""A stand-in deploy backend for manager-level tests (#4412 L2).

``DeployManagerCore.deploy_profile`` asks a backend for the digest its
registry reports and for one pinned version per ``[secrets]`` entry before
it deploys, and refuses a backend that does not declare those operations
(X1). This fake declares and implements exactly them, records every call,
and never touches a cloud, a registry or a secret store.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

from kestrel_sovereign.features.deploy.contract import (
    ContractOperation,
    ImageDigestRef,
    SecretStoreKind,
    VersionedSecretRef,
)
from kestrel_sovereign.features.deploy.secrets import parse_secret_reference

#: The digest every image of this fake resolves to.
FAKE_DIGEST = "sha256:" + "e" * 64


class FakeReleaseBackend:
    """Declares DEPLOY, PUSH_IMAGE and RESOLVE_SECRET; records each call."""

    contract_operations = frozenset(
        {
            ContractOperation.DEPLOY,
            ContractOperation.PUSH_IMAGE,
            ContractOperation.RESOLVE_SECRET,
        }
    )
    secret_store_kind = SecretStoreKind.SECRET_MANAGER
    registry = "gcr.io/test-project"

    def __init__(self) -> None:
        self.digest_reads: List[Tuple[str, str]] = []
        self.resolved: List[str] = []
        self.deploy_calls: List[Dict[str, Any]] = []

    def push_image(self, *args: Any, **kwargs: Any) -> ImageDigestRef:
        raise AssertionError("a deploy never pushes an image")

    def image_digest(
        self, profile: Any, image_name: str, tag: str, *, require_index: bool = False
    ) -> ImageDigestRef:
        self.digest_reads.append((image_name, tag))
        return ImageDigestRef(f"{self.registry}/{image_name}", FAKE_DIGEST)

    def resolve_secret(self, profile: Any, reference: str) -> VersionedSecretRef:
        """Pin ``<name>`` to version 1 and ``<name>:<n>`` to ``n``."""
        self.resolved.append(reference)
        name, version = parse_secret_reference(reference)
        return VersionedSecretRef(self.secret_store_kind, name, version or "1")

    async def deploy(
        self,
        *,
        image: ImageDigestRef,
        service_name: str,
        profile: Any,
        secrets: Optional[Mapping[str, VersionedSecretRef]] = None,
    ) -> Dict[str, Any]:
        self.deploy_calls.append(
            {"image": image, "service_name": service_name, "profile": profile, "secrets": secrets}
        )
        return self.deploy_result(service_name)

    def deploy_result(self, service_name: str) -> Dict[str, Any]:
        return {"service_url": "https://stub", "revision": "stub-rev-1"}
