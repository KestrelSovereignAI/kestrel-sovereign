"""Signed constitution amendment/reanchor artifacts."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from kestrel_sovereign.identity.hybrid_keypair import (
    HybridKeypair,
    sign_hybrid,
    verify_hybrid,
)
from kestrel_sovereign.security.crypto_suite import (
    ALG_ECDSA_SECP256K1_SHA256,
    get_suite,
)
from kestrel_sovereign.security.signature_verification import (
    policy_for_trusted_methods,
)
from kestrel_sovereign.security.verify_policy import VerifyPolicy


ARTIFACT_TYPE = "kestrel.constitution.reanchor.v1"
ARTIFACT_VERSION = 1
MAX_REANCHOR_ARTIFACT_BYTES = 1024 * 1024


@dataclass(frozen=True)
class AmendmentArtifactVerification:
    ok: bool
    reason: str
    signer: str = ""
    constitution_sha256: str = ""


class AmendmentArtifactError(ValueError):
    """A detached reanchor artifact cannot be read or verified."""


def canonical_amendment_bytes(artifact: Mapping[str, Any]) -> bytes:
    """Return the stable byte payload signed by an amendment authority."""
    signed_fields = {
        "artifact_type": artifact.get("artifact_type"),
        "version": artifact.get("version"),
        "signer": artifact.get("signer"),
        "subject": artifact.get("subject"),
        "constitution_sha256": artifact.get("constitution_sha256"),
        "created_at": artifact.get("created_at"),
        "reason": artifact.get("reason", ""),
    }
    for extra in (
        "transition", "grant_baseline", "historical_promises", "emancipation_activation",
        "legacy_fixed_amendment", "offline_grant_observation", "publisher_release", "workspace_disposition",
    ):
        if extra in artifact:
            signed_fields[extra] = artifact[extra]
    return json.dumps(
        signed_fields,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def build_legacy_signed_reanchor_artifact(
    *,
    signer_did: str,
    constitution_sha256: str,
    private_key: ec.EllipticCurvePrivateKey,
    created_at: Optional[str] = None,
    reason: str = "",
    kid: str = "keys-1",
    transition: Mapping[str, Any] | None = None,
    grant_baseline: Mapping[str, Any] | None = None,
    offline_grant_observation: Mapping[str, Any] | None = None,
    publisher_release: Mapping[str, str] | None = None,
    historical_promises: list[Mapping[str, Any]] | None = None,
    emancipation_activation: Mapping[str, Any] | None = None,
    legacy_fixed_amendment: Mapping[str, Any] | None = None,
    workspace_disposition: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a detached ECDSA-signed reanchor artifact for operator tooling."""
    artifact: dict[str, Any] = {
        "artifact_type": ARTIFACT_TYPE,
        "version": ARTIFACT_VERSION,
        "signer": signer_did,
        "subject": "constitution_reanchor",
        "constitution_sha256": constitution_sha256,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "reason": reason,
    }
    if transition is not None:
        artifact["transition"] = dict(transition)
    if grant_baseline is not None:
        artifact["grant_baseline"] = dict(grant_baseline)
    if offline_grant_observation is not None:
        artifact["offline_grant_observation"] = dict(offline_grant_observation)
    if publisher_release is not None:
        artifact["publisher_release"] = dict(publisher_release)
    if historical_promises is not None:
        artifact["historical_promises"] = [dict(item) for item in historical_promises]
    if emancipation_activation is not None:
        artifact["emancipation_activation"] = dict(emancipation_activation)
    if legacy_fixed_amendment is not None:
        artifact["legacy_fixed_amendment"] = dict(legacy_fixed_amendment)
    if workspace_disposition is not None:
        artifact["workspace_disposition"] = dict(workspace_disposition)
    suite = get_suite(ALG_ECDSA_SECP256K1_SHA256)
    sig = suite.sign(canonical_amendment_bytes(artifact), private_key)
    artifact["signature"] = {
        "alg": ALG_ECDSA_SECP256K1_SHA256,
        "kid": kid,
        "sig": sig.hex(),
    }
    return artifact


def build_hybrid_signed_reanchor_artifact(
    *,
    signer_did: str,
    constitution_sha256: str,
    keypair: HybridKeypair,
    created_at: Optional[str] = None,
    reason: str = "",
    classical_kid: str = "key-1",
    pq_kid: str = "key-2",
    transition: Mapping[str, Any] | None = None,
    grant_baseline: Mapping[str, Any] | None = None,
    offline_grant_observation: Mapping[str, Any] | None = None,
    publisher_release: Mapping[str, str] | None = None,
    historical_promises: list[Mapping[str, Any]] | None = None,
    emancipation_activation: Mapping[str, Any] | None = None,
    legacy_fixed_amendment: Mapping[str, Any] | None = None,
    workspace_disposition: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a detached hybrid-signed reanchor artifact for operator tooling."""
    artifact: dict[str, Any] = {
        "artifact_type": ARTIFACT_TYPE,
        "version": ARTIFACT_VERSION,
        "signer": signer_did,
        "subject": "constitution_reanchor",
        "constitution_sha256": constitution_sha256,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "reason": reason,
    }
    if transition is not None:
        artifact["transition"] = dict(transition)
    if grant_baseline is not None:
        artifact["grant_baseline"] = dict(grant_baseline)
    if offline_grant_observation is not None:
        artifact["offline_grant_observation"] = dict(offline_grant_observation)
    if publisher_release is not None:
        artifact["publisher_release"] = dict(publisher_release)
    if historical_promises is not None:
        artifact["historical_promises"] = [dict(item) for item in historical_promises]
    if emancipation_activation is not None:
        artifact["emancipation_activation"] = dict(emancipation_activation)
    if legacy_fixed_amendment is not None:
        artifact["legacy_fixed_amendment"] = dict(legacy_fixed_amendment)
    if workspace_disposition is not None:
        artifact["workspace_disposition"] = dict(workspace_disposition)
    artifact["signatures"] = sign_hybrid(
        canonical_amendment_bytes(artifact),
        keypair,
        classical_kid=classical_kid,
        pq_kid=pq_kid,
    )
    return artifact


def verify_reanchor_artifact(
    artifact: Mapping[str, Any],
    *,
    trusted_did_document: Mapping[str, Any],
    expected_constitution_sha256: str,
) -> AmendmentArtifactVerification:
    """Verify a reanchor artifact against the trusted Sovereign root DID doc."""
    signer = str(artifact.get("signer") or "")
    constitution_sha256 = str(artifact.get("constitution_sha256") or "")
    trusted_did = str(trusted_did_document.get("id") or "")

    if artifact.get("artifact_type") != ARTIFACT_TYPE:
        return AmendmentArtifactVerification(False, "unsupported artifact_type", signer)
    if artifact.get("version") != ARTIFACT_VERSION:
        return AmendmentArtifactVerification(False, "unsupported artifact version", signer)
    if artifact.get("subject") != "constitution_reanchor":
        return AmendmentArtifactVerification(
            False,
            "artifact subject is not constitution_reanchor",
            signer,
        )
    if not signer:
        return AmendmentArtifactVerification(False, "artifact has no signer DID")
    if signer != trusted_did:
        return AmendmentArtifactVerification(
            False,
            f"artifact signer {signer!r} is not trusted Sovereign DID {trusted_did!r}",
            signer,
            constitution_sha256,
        )
    if constitution_sha256 != expected_constitution_sha256:
        return AmendmentArtifactVerification(
            False,
            "artifact constitution_sha256 does not match the constitution bytes",
            signer,
            constitution_sha256,
        )

    ok, reason = verify_detached_signature(
        canonical_amendment_bytes(artifact),
        artifact,
        trusted_did_document=trusted_did_document,
    )
    return AmendmentArtifactVerification(ok, reason, signer, constitution_sha256)


def verify_detached_signature(
    data: bytes,
    artifact: Mapping[str, Any],
    *,
    trusted_did_document: Mapping[str, Any],
) -> tuple[bool, str]:
    """Verify ``artifact``'s detached signature over ``data``.

    The one signature check for every Sovereign-signed constitution artifact:
    reanchor artifacts, constitution source descriptors, corpus exclusion
    manifests and workspace dispositions. A hybrid ``signatures`` list must
    satisfy ``HYBRID_REQUIRED`` against the trusted document's
    ``verificationMethod`` entries. Otherwise a legacy secp256k1
    ``signature`` must verify against the ``publicKey`` entry its ``kid``
    names. That legacy path is open only when the TRUSTED document allows
    it (:func:`policy_for_trusted_methods`). Once the trust root holds a
    post-quantum key, an artifact cannot choose the classical half by
    leaving its ``signatures`` out. Returns ``(ok, reason)``; never raises
    for malformed material.
    """
    trusted_policy = policy_for_trusted_methods(
        trusted_did_document.get("verificationMethod") or []
    )
    signatures = artifact.get("signatures")
    if signatures:
        if not isinstance(signatures, list):
            return False, "artifact signatures must be a list"
        result = verify_hybrid(
            data,
            signatures,
            trusted_did_document.get("verificationMethod") or [],
            policy=VerifyPolicy.HYBRID_REQUIRED,
        )
        return (
            result.ok,
            result.reason
            if result.ok
            else f"hybrid signature check failed: {result.reason}",
        )

    if trusted_policy is not VerifyPolicy.LEGACY_ALLOWED:
        return False, (
            "the trusted DID document holds a post-quantum key, or a key "
            "this verifier cannot read, so it requires hybrid signatures; "
            "the artifact carries none, and a legacy-only signature is refused"
        )
    signature = artifact.get("signature")
    if not isinstance(signature, Mapping):
        return False, "artifact has no signature"
    if signature.get("alg") != ALG_ECDSA_SECP256K1_SHA256:
        return False, "unsupported signature algorithm"

    public_keys = trusted_did_document.get("publicKey") or []
    kid = str(signature.get("kid") or "")
    trusted_key = None
    for key in public_keys:
        key_id = str(key.get("id") or "")
        if key_id.rsplit("#", 1)[-1] == kid:
            trusted_key = key
            break
    if trusted_key is None:
        return False, f"trusted DID doc has no public key for kid {kid!r}"
    public_key_hex = trusted_key.get("publicKeyHex")
    if not public_key_hex:
        return False, "trusted DID public key has no publicKeyHex"
    try:
        public_key = ec.EllipticCurvePublicKey.from_encoded_point(
            ec.SECP256K1(),
            bytes.fromhex(public_key_hex),
        )
        sig_bytes = bytes.fromhex(str(signature.get("sig") or ""))
    except ValueError as exc:
        return False, f"malformed signature material: {exc}"

    suite = get_suite(ALG_ECDSA_SECP256K1_SHA256)
    if not suite.verify(data, sig_bytes, public_key):
        return False, "legacy ECDSA signature check failed"
    return True, "signature valid (legacy ecdsa)"


def load_verified_reanchor_artifact(
    artifact_path: str | Path,
    *,
    trusted_did_document: Mapping[str, Any],
    expected_constitution_sha256: str,
) -> tuple[bytes, dict[str, Any], AmendmentArtifactVerification]:
    """Read and verify one detached artifact without mutating any state.

    Runtime chat reanchor and the offline CLI both use this function so their
    authorization semantics cannot drift.  Callers must complete this
    preflight before taking a backup or opening a write transaction.
    """

    path = Path(artifact_path)
    try:
        with path.open("rb") as artifact_file:
            artifact_bytes = artifact_file.read(MAX_REANCHOR_ARTIFACT_BYTES + 1)
        if len(artifact_bytes) > MAX_REANCHOR_ARTIFACT_BYTES:
            raise AmendmentArtifactError(
                f"Signed amendment artifact {path} exceeds the "
                f"{MAX_REANCHOR_ARTIFACT_BYTES}-byte maximum."
            )
        artifact = json.loads(artifact_bytes.decode("utf-8"))
    except AmendmentArtifactError:
        raise
    except FileNotFoundError as exc:
        raise AmendmentArtifactError(
            f"Signed amendment artifact not found: {path}"
        ) from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AmendmentArtifactError(
            f"Failed to read signed amendment artifact {path}: {exc}"
        ) from exc
    if not isinstance(artifact, dict):
        raise AmendmentArtifactError(
            f"Signed amendment artifact {path} must contain one JSON object."
        )

    verification = verify_reanchor_artifact(
        artifact,
        trusted_did_document=trusted_did_document,
        expected_constitution_sha256=expected_constitution_sha256,
    )
    if not verification.ok:
        raise AmendmentArtifactError(
            f"Signed amendment verification failed: {verification.reason}"
        )
    return artifact_bytes, artifact, verification


def did_document_from_legacy_public_key(
    did: str,
    public_key: ec.EllipticCurvePublicKey,
) -> dict[str, Any]:
    """Build the legacy DID-doc shape used by inception for tests/tooling."""
    public_key_hex = public_key.public_bytes(
        encoding=Encoding.X962,
        format=PublicFormat.UncompressedPoint,
    ).hex()
    return {
        "id": did,
        "publicKey": [
            {
                "id": f"{did}#keys-1",
                "type": "EcdsaSecp256k1VerificationKey2019",
                "controller": did,
                "publicKeyHex": public_key_hex,
            }
        ],
    }
