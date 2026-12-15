"""
Deploy Feature.

Self-deployment functionality for Kestrel agents to containerized cloud platforms.
"""

from .contract import (
    SERVICE_OPERATIONS,
    CapabilityDeclarationError,
    ContractOperation,
    ImageDigestRef,
    InexactIdentityError,
    JobExecutionId,
    MissingCapabilityError,
    RevisionId,
    SecretStoreKind,
    VersionedSecretRef,
    declared_capabilities,
    require_capabilities,
)
from .core import DeployManagerCore
from .feature import DeployFeature
from .manager import DeployManager
from .models import (
    ControlPlaneStatus,
    DeployStatus,
    DeployProviderType,
    DeploymentProfile,
    DeploymentSession,
    DeployManagerError,
    ReadinessCheck,
    ReadinessStatus,
)

__all__ = [
    "SERVICE_OPERATIONS",
    "CapabilityDeclarationError",
    "ContractOperation",
    "ImageDigestRef",
    "InexactIdentityError",
    "JobExecutionId",
    "MissingCapabilityError",
    "RevisionId",
    "SecretStoreKind",
    "VersionedSecretRef",
    "declared_capabilities",
    "require_capabilities",
    "ControlPlaneStatus",
    "DeployStatus",
    "DeployProviderType",
    "DeploymentProfile",
    "DeploymentSession",
    "DeployManagerError",
    "ReadinessCheck",
    "ReadinessStatus",
    "DeployManagerCore",
    "DeployManager",
    "DeployFeature",
]
