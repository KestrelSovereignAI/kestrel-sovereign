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
    JobOutcome,
    JobSubmissionPhase,
    JobSubmitError,
    MissingCapabilityError,
    QuiesceError,
    QuiesceRecord,
    Revision,
    RevisionId,
    SecretStoreKind,
    SubmitIntent,
    SubmitIntentRecorder,
    VersionedSecretRef,
    declared_capabilities,
    require_capabilities,
    require_image_digest,
    require_release_id,
    require_release_tag,
    require_revision_suffix,
    require_secret_refs,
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
from .registry import ImageRegistry, RegistryCredentials, RegistryError
from .secrets import SecretStore, parse_secret_reference

__all__ = [
    "SERVICE_OPERATIONS",
    "CapabilityDeclarationError",
    "ContractOperation",
    "ImageDigestRef",
    "InexactIdentityError",
    "JobExecutionId",
    "JobOutcome",
    "JobSubmissionPhase",
    "JobSubmitError",
    "MissingCapabilityError",
    "QuiesceError",
    "QuiesceRecord",
    "Revision",
    "RevisionId",
    "SecretStoreKind",
    "SubmitIntent",
    "SubmitIntentRecorder",
    "VersionedSecretRef",
    "declared_capabilities",
    "require_capabilities",
    "require_image_digest",
    "require_release_id",
    "require_release_tag",
    "require_revision_suffix",
    "require_secret_refs",
    "ImageRegistry",
    "RegistryCredentials",
    "RegistryError",
    "SecretStore",
    "parse_secret_reference",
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
