"""
Deploy Provider Abstract Base Class.

Defines the interface that all deployment providers must implement.
"""

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Dict, FrozenSet, List, Mapping, Optional

from ..contract import (
    ContractOperation,
    ImageDigestRef,
    SecretStoreKind,
    VersionedSecretRef,
    require_secret_refs,
)
from ..models import DeployManagerError
from ._health import probe_http_health

if TYPE_CHECKING:
    from ..models import DeploymentProfile

logger = logging.getLogger(__name__)


#: The profile tables that declare pinned secrets: env var -> secret, and
#: absolute file path -> secret (#4412 L3b).
_SECRET_DECLARATIONS = ("secrets", "secret_files")


def require_declared_secret_refs(
    profile: "DeploymentProfile", refs: object, store: SecretStoreKind, *, field: str = "secrets"
) -> Mapping[str, VersionedSecretRef]:
    """The pinned refs a deploy sends: one for every entry of the profile's ``field``.

    ``field`` is ``secrets`` (refs keyed by env var) or ``secret_files``
    (refs keyed by absolute file path). ``refs`` must hold
    :class:`VersionedSecretRef` values of ``store`` only (see
    :func:`~..contract.require_secret_refs`), and must cover every entry the
    profile declares there: a declared secret is never dropped, and the
    profile's own strings are never sent in its place.
    """
    if field not in _SECRET_DECLARATIONS:
        raise ValueError(f"field must be one of {', '.join(_SECRET_DECLARATIONS)}, not {field!r}")
    checked = require_secret_refs({} if refs is None else refs, store)
    declared = profile.secrets if field == "secrets" else profile.secret_files
    missing = sorted(set(declared) - set(checked))
    if missing:
        raise DeployManagerError(
            f"no pinned reference was passed for declared {field} {', '.join(missing)}; "
            "resolve them through the backend's secret store before deploying"
        )
    return checked


class DeployProvider(ABC):
    """Abstract provider that knows how to deploy agents to cloud platforms.

    Each backend declares the release-contract operations it implements in
    ``contract_operations`` (#4412 X1). The base declares none, so a subclass
    that does not declare is refused by every release strategy, whatever
    methods it has. See :mod:`kestrel_sovereign.features.deploy.contract`.

    What an operation returns or raises when its provider call fails is
    shared policy (#2540), in :mod:`.policy`: a backend keeps its own SDK
    calls and ``try``/``except`` and takes the failure result from there.
    """

    contract_operations: ClassVar[FrozenSet[ContractOperation]] = frozenset()

    @abstractmethod
    async def deploy(
        self,
        image: ImageDigestRef,
        service_name: str,
        profile: "DeploymentProfile",
        env_vars: Optional[Dict[str, str]] = None,
        secrets: Optional[Mapping[str, VersionedSecretRef]] = None,
    ) -> Dict[str, Any]:
        """
        Deploy an agent to the cloud platform.

        Args:
            image: The image, pinned by digest (#4412 X2); a tag is refused.
            service_name: Name of the service to create/update
            profile: Deployment profile with configuration
            env_vars: Environment variables to set
            secrets: Env var -> pinned secret reference, covering every
                ``profile.secrets`` entry. References only: a deploy never
                takes a secret value (rv-4412-1 item 2).

        Returns:
            Deployment info dict with keys: service_url, revision, status
        """
        ...

    @abstractmethod
    async def get_status(self, service_name: str) -> Dict[str, Any]:
        """
        Get the current status of a deployed service.

        Args:
            service_name: Name of the service

        Returns:
            Status dict with keys: status, service_url, revision, health
        """
        ...

    @abstractmethod
    async def teardown(self, service_name: str) -> Dict[str, Any]:
        """
        Delete a deployed service.

        Args:
            service_name: Name of the service to delete

        Returns:
            Result dict with keys: status, message
        """
        ...

    @abstractmethod
    async def get_logs(self, service_name: str, lines: int = 100) -> str:
        """
        Get recent logs from a deployed service.

        Args:
            service_name: Name of the service
            lines: Number of log lines to retrieve

        Returns:
            Log output as string
        """
        ...

    @abstractmethod
    async def list_deployments(self) -> List[Dict[str, Any]]:
        """
        List all agent deployments.

        Returns:
            List of deployment dicts with keys: name, status, url, created
        """
        ...

    async def health_check(self, url: str) -> Dict[str, Any]:
        """
        Check health of a deployed service.

        Args:
            url: Service URL to check

        Returns:
            Health result dict with keys: healthy, status_code, response_time
        """
        result = await probe_http_health(url)
        if "error" in result:
            logger.warning("Health check failed: %s", result["error"])
        return dict(result)

    def cleanup(self) -> None:
        """
        Clean up provider resources (temp files, credentials, etc.).

        Called during explicit teardown or when the provider is no longer needed.
        Subclasses should override to clean up provider-specific resources.
        """
