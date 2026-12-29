#!/usr/bin/env python3
"""
Identity Signing: DID-based cryptographic signing for identity packages.

This module provides functions for signing and verifying AgentIdentityPackage
instances using the agent's DID key pair.

The signing process:
1. Compute content hash of package (excluding signature fields)
2. Sign the hash using the agent's private key (secp256k1/ECDSA)
3. Store signature in the package

Verification:
1. Recompute content hash
2. Verify signature using the public key from DID document
"""
import logging
from pathlib import Path
from typing import Optional, Tuple

from kestrel_sovereign.security.signature_verification import (
    policy_for_trusted_methods,
)
from kestrel_sovereign.security.verify_policy import VerifyPolicy

from .identity_package import AgentIdentityPackage
from .portable_trust import legacy_package_refusal
from .protected_export import (
    configured_identity_export_roots,
    write_protected_identity_export,
)

logger = logging.getLogger(__name__)


class SigningError(Exception):
    """Error during signing operation."""
    pass


class VerificationError(Exception):
    """Error during verification operation."""
    pass


def extract_address_from_did(did: str) -> str:
    """
    Extract Ethereum address from DID.

    Args:
        did: DID string like "did:pkh:eip155:1:{address}"

    Returns:
        The Ethereum address portion

    Raises:
        ValueError: If DID format is invalid
    """
    parts = did.split(":")
    if len(parts) < 5 or parts[0] != "did":
        raise ValueError(f"Invalid DID format: {did}")
    return parts[4]


def get_key_id(did: str) -> str:
    """
    Get the key ID used for storage from a DID.

    Args:
        did: The agent's DID

    Returns:
        Key ID like "kestrel_{address}"
    """
    address = extract_address_from_did(did)
    return f"kestrel_{address}"


def _load_local_identity_for_did(did: str, storage_dir):
    """Load the local trust-anchor identity for ``did``.

    - ``did:pkh`` (classical / rotated): via the legacy key id.
    - ``did:web`` (born-hybrid, #2397): via the slug-based loader —
      then require the loaded identity to actually BE ``did`` so a
      data dir holding a different born-hybrid agent can't anchor a
      package for someone else's DID.

    Raises FileNotFoundError when no matching identity is on disk
    (same contract as ``load_agent_identity``).
    """
    from kestrel_sovereign.identity.runtime_identity import load_agent_identity

    if did.startswith("did:web:"):
        identity = load_agent_identity(None, storage_dir=storage_dir)
        if identity.new_did != did:
            raise FileNotFoundError(
                f"local born-hybrid identity is {identity.new_did!r}, "
                f"not {did!r} — no local key custody for this DID."
            )
        return identity
    return load_agent_identity(get_key_id(did), storage_dir=storage_dir)


def _load_stored_did_document(did: str, storage_dir) -> Optional[dict]:
    """The receiver's stored DID document for ``did``, or ``None`` if absent.

    Stored documents are keyed by a ``did:pkh`` address (``{key_id}.json``);
    a ``did:web`` identity keeps its keys in its local identity instead, so
    it has none here. A document that exists but cannot be read raises
    ``OSError`` or ``ValueError``: unreadable trusted evidence is not the
    same as none.
    """
    import json

    if did.startswith("did:web:"):
        return None
    base = Path(storage_dir) if storage_dir is not None else None
    if base is None:
        from kestrel_sovereign.storage import get_default_agent_data_dir
        base = Path(get_default_agent_data_dir())
    did_path = base / f"{get_key_id(did)}.json"
    if not did_path.exists():
        return None
    with open(did_path, "r", encoding="utf-8") as f:
        document = json.load(f)
    if not isinstance(document, dict):
        raise ValueError(f"stored DID document at {did_path} is not an object")
    return document


def _receiver_policy(did: str, storage_dir) -> Tuple[VerifyPolicy, str]:
    """The signature policy the receiver's own evidence for ``did`` requires.

    Returns the policy and the name of the evidence that set it. That
    evidence is the receiver's local identity (a rotated or born-hybrid
    identity holds a post-quantum key) or its stored DID document. A package
    cannot lower this policy: every path that accepts a package, the
    portable one included, applies it. No local evidence at all leaves
    ``LEGACY_ALLOWED``. Failures other than a missing identity propagate.
    """
    try:
        anchor = _load_local_identity_for_did(did, storage_dir)
    except FileNotFoundError:
        anchor = None
    if anchor is not None and anchor.is_hybrid:
        return VerifyPolicy.HYBRID_REQUIRED, "The receiver's local identity"
    document = _load_stored_did_document(did, storage_dir)
    if document is not None:
        policy = policy_for_trusted_methods(
            document.get("verificationMethod") or []
        )
        if policy is not VerifyPolicy.LEGACY_ALLOWED:
            return policy, "The receiver's stored DID document"
    return VerifyPolicy.LEGACY_ALLOWED, ""


def sign_package(
    package: AgentIdentityPackage,
    storage_dir: Optional[Path] = None,
) -> AgentIdentityPackage:
    """
    Sign an identity package using the agent's private key.

    Behavior:

    - **Hybrid agent** (post-rotation ceremony): populates the v2
      ``signatures`` array with both an Ed25519 and an ML-DSA-65
      signature via ``sign_hybrid``, AND keeps a legacy ECDSA hex
      in ``signature`` so v1 readers (importers that predate the
      v2 array) still verify.
    - **Legacy agent** (pre-ceremony): populates ``signature`` only,
      same shape as before.

    The v2 array is the authoritative form; v1 readers fall back to
    ``signature``. ``content_hash`` is unchanged in either path.

    Args:
        package: The identity package to sign
        storage_dir: Directory containing the agent's keys

    Returns:
        The package with content_hash + signature(s) populated.

    Raises:
        SigningError: If signing fails
    """
    try:
        # Try hybrid load first: if a succession statement exists in
        # storage_dir, this returns the AgentIdentity with both halves
        # of the hybrid keypair. Pre-ceremony agents fall through.
        # Codex P2 catch: only FileNotFoundError (no key/DID on disk)
        # is a legitimate fall-through to legacy. RuntimeIdentityError
        # signals an INCONSISTENT post-ceremony state (succession
        # statement present but hybrid keys missing/corrupt) and must
        # propagate — silently downgrading would emit non-hybrid
        # signatures for an agent that should be hybrid-only, masking
        # a security-critical key-state problem.
        from kestrel_sovereign.identity.runtime_identity import (
            RuntimeIdentityError,
        )
        agent_identity = None
        try:
            agent_identity = _load_local_identity_for_did(
                package.did, storage_dir,
            )
        except FileNotFoundError as e:
            if package.did.startswith("did:web:"):
                # Born-hybrid DIDs have no legacy key file to fall
                # through to — an absent identity means we cannot sign.
                raise SigningError(
                    f"No local born-hybrid identity for {package.did!r}: {e}"
                )
            logger.debug(f"No identity on disk yet, using legacy path: {e}")
        except RuntimeIdentityError:
            # Inconsistent post-ceremony state — fail loud, do NOT
            # downgrade to legacy.
            raise

        from kestrel_sovereign.security.crypto_suite import (
            ALG_ECDSA_SECP256K1_SHA256, get_suite,
        )
        secp = get_suite(ALG_ECDSA_SECP256K1_SHA256)

        if agent_identity is not None and agent_identity.is_hybrid:
            # Hybrid path: populate v2 signatures array with sign_hybrid
            # output, plus a legacy ECDSA in signature for v1 fallback.
            #
            # Order matters: ``compute_content_hash`` for a v2 package
            # INCLUDES ``verification_methods`` in the hashed payload
            # (so an attacker can't swap pubkeys post-sign). We must
            # set verification_methods BEFORE computing the hash. The
            # `signature` / `signatures` / `content_hash` fields are
            # explicitly excluded by ``compute_content_hash`` so we
            # populate them after.
            from kestrel_sovereign.identity.hybrid_keypair import sign_hybrid
            vms = agent_identity.new_verification_methods or []
            package.verification_methods = list(vms)
            from kestrel_sovereign.identity.portable_trust import (
                build_identity_trust_bundle,
            )
            package.identity_trust = build_identity_trust_bundle(agent_identity)

            content_hash = package.compute_content_hash()
            package.content_hash = content_hash

            classical_kid = vms[0]["id"].rsplit("#", 1)[-1] if vms else "key-1"
            pq_kid = (
                vms[1]["id"].rsplit("#", 1)[-1] if len(vms) > 1 else "key-2"
            )
            hybrid_sigs = sign_hybrid(
                content_hash.encode("utf-8"),
                agent_identity.hybrid_keypair,
                classical_kid=classical_kid,
                pq_kid=pq_kid,
            )
            package.signatures = list(hybrid_sigs)
            # Codex P2 catch: a "legacy v1 ECDSA fallback" on
            # ``package.signature`` is NOT actually backward-compatible
            # here. The v2 ``compute_content_hash`` includes
            # ``verification_methods`` in the canonical bytes, while v1
            # readers compute it without those fields — the hash
            # mismatches before any signature even gets checked.
            # Keeping a stale signature that will never verify is worse
            # than no signature, so leave .signature empty for hybrid
            # agents. The v2 ``signatures`` array is the authoritative
            # form and every Wave 1+ reader prefers it.
            package.signature = ""
            logger.info(
                f"Signed package for {package.did[:20]}... HYBRID "
                f"(ed25519 + ml-dsa-65, v2 only)"
            )
            return package

        # Legacy path: single ECDSA signature, hex-encoded.  A normally
        # provisioned identity also carries its self-certifying public trust
        # root, allowing a fresh target to verify without private custody.
        if agent_identity is not None:
            from kestrel_sovereign.identity.portable_trust import (
                build_identity_trust_bundle,
            )
            package.identity_trust = build_identity_trust_bundle(agent_identity)
            package.verification_methods = list(
                package.identity_trust["root_verification_methods"]
            )
        content_hash = package.compute_content_hash()
        package.content_hash = content_hash

        from kestrel_sovereign.inception_service import load_kestrel_identity
        key_id = get_key_id(package.did)
        private_key, _ = load_kestrel_identity(key_id, storage_dir)
        signature = secp.sign(content_hash.encode("utf-8"), private_key)
        package.signature = signature.hex()
        logger.info(f"Signed package for {package.did[:20]}... (legacy ecdsa)")
        return package

    except FileNotFoundError as e:
        raise SigningError(f"Private key not found: {e}")
    except Exception as e:
        raise SigningError(f"Signing failed: {e}")


def verify_package_signature(
    package: AgentIdentityPackage,
    storage_dir: Optional[Path] = None,
    trust_policy=None,
) -> Tuple[bool, str]:
    """
    Verify the signature on an identity package.

    Verification order:

    1. **Content hash check** — recompute from the package and compare
       to ``package.content_hash``. Mismatch means the package was
       modified after signing.
    2. **v2 hybrid signatures** — if ``package.signatures`` is non-empty,
       use it as the authoritative form. Both ed25519 AND ml-dsa-65
       must be present and verify (HYBRID_REQUIRED on identity-package
       signing). Local custody is preferred; on a fresh target the embedded
       methods are accepted only through chain-bound portable trust evidence.
    3. **Legacy v1 fallback** — if ``signatures`` is empty, fall back to
       ``package.signature`` (single ECDSA hex over content_hash) for
       v1 packages that predate the v2 array.
    4. **Portable fallback** — a missing local identity can be replaced by a
       self-certifying root plus signed succession chain, or by an explicitly
       receiver-pinned did:web root. Self-declared did:web keys are rejected.

    Args:
        package: The identity package to verify
        storage_dir: Directory containing the agent's DID document
        trust_policy: Optional receiver-owned root pins and revocations.

    Returns:
        Tuple of (is_valid, message)
    """
    if not package.content_hash:
        return False, "Package has no content hash"

    # Step 1: content hash unchanged
    computed_hash = package.compute_content_hash()
    if computed_hash != package.content_hash:
        return False, "Content hash mismatch - package may have been modified"

    # Step 2: prefer v2 signatures array if it actually carries hybrid
    # algs. Codex P1 catch: ``AgentIdentityPackage.from_dict`` synthesizes
    # a single-entry ``signatures`` array tagged ``ecdsa-secp256k1-sha256``
    # for v1 packages on load, so a non-empty ``signatures`` is NOT
    # sufficient to conclude a package is hybrid. Route by the alg in
    # the array — hybrid algs use v2 verify, classical-only routes to
    # the legacy hex verifier.
    from kestrel_sovereign.security.crypto_suite import (
        ALG_ED25519, ALG_ML_DSA_65,
    )
    has_hybrid_sig = any(
        (s.get("alg") if isinstance(s, dict) else None)
        in (ALG_ED25519, ALG_ML_DSA_65)
        for s in (package.signatures or [])
    )
    if has_hybrid_sig:
        return _verify_v2_signatures(package, storage_dir, trust_policy)

    # Step 3: legacy v1 fallback, open only when the receiver's own
    # evidence for this DID allows it. That refusal is final: the package's
    # own shape, its portable bundle included, never picks the policy.
    if not package.signature:
        return False, "Package is not signed"
    try:
        receiver_policy, evidence = _receiver_policy(package.did, storage_dir)
        if receiver_policy is not VerifyPolicy.LEGACY_ALLOWED:
            return False, legacy_package_refusal(package.did, evidence)
        from kestrel_sovereign.inception_service import load_kestrel_identity
        key_id = get_key_id(package.did)
        private_key, _ = load_kestrel_identity(key_id, storage_dir)
        public_key = private_key.public_key()

        from kestrel_sovereign.security.crypto_suite import (
            ALG_ECDSA_SECP256K1_SHA256, get_suite,
        )
        signature_bytes = bytes.fromhex(package.signature)
        suite = get_suite(ALG_ECDSA_SECP256K1_SHA256)
        if suite.verify(
            package.content_hash.encode("utf-8"),
            signature_bytes,
            public_key,
        ):
            return True, "Signature valid (legacy ecdsa)"
        return False, "Invalid signature"

    except FileNotFoundError:
        # Prefer a same-host DID document for old packages.  New packages can
        # fall back to their chain-bound public evidence on an empty target.
        local_result = _verify_with_did_document(package, storage_dir)
        if local_result[0] or not package.identity_trust:
            return local_result
        from kestrel_sovereign.identity.portable_trust import (
            verify_portable_package,
        )
        return verify_portable_package(package, trust_policy)
    except Exception as e:
        return False, f"Verification failed: {e}"


def _verify_v2_signatures(
    package: AgentIdentityPackage,
    storage_dir: Optional[Path] = None,
    trust_policy=None,
) -> Tuple[bool, str]:
    """Verify the v2 ``signatures`` array on a hybrid identity package.

    Both ed25519 AND ml-dsa-65 signatures must be present and crypto-
    verify. Stripping the PQ half is rejected (HYBRID_REQUIRED).

    **Trust anchor**: the receiver's local AgentIdentity (loaded from
    ``storage_dir``), NOT the verification_methods embedded inside
    the package. Codex P1 catch: an attacker could otherwise create
    a package claiming a victim DID, embed their own keys in the
    package's verification_methods, sign with those keys, and have
    self-validation succeed. We resolve pubkeys from the receiver's
    actual on-disk identity for the claimed ``package.did`` and
    require the package's verification_methods to MATCH (anti-tamper)
    — but we never *trust* the package's own VMs as the source of truth.
    """
    from kestrel_sovereign.security.crypto_suite import (
        ALG_ED25519, ALG_ML_DSA_65, get_suite,
    )
    from kestrel_sovereign.security.multikey import (
        multibase_to_public_key,
    )

    # Trust anchor: load the agent's hybrid identity from the
    # receiver's local agent_data. This is the same convention the
    # legacy ECDSA path uses — the receiver's local custody IS the
    # trust anchor. We never trust the package's self-supplied VMs.
    #
    # If local custody is absent, #2608's portable verifier walks the
    # package's signed succession chain from a self-certifying or explicitly
    # pinned root. It never treats an arbitrary did:web fetch as authority.
    try:
        anchor = _load_local_identity_for_did(package.did, storage_dir)
    except FileNotFoundError:
        if package.identity_trust:
            from kestrel_sovereign.identity.portable_trust import (
                verify_portable_package,
            )
            # A stored DID document is the receiver's own evidence; the
            # package's chain cannot lower the policy it sets.
            try:
                floor, evidence = _receiver_policy(package.did, storage_dir)
            except (OSError, ValueError) as e:
                return False, f"Cannot read the receiver's stored DID document: {e}"
            return verify_portable_package(
                package, trust_policy,
                minimum_policy=floor, minimum_policy_source=evidence,
            )
        return False, (
            f"Cannot verify v2 hybrid package: no local identity "
            f"for {package.did!r} and the package has no chain-bound "
            f"portable trust evidence."
        )
    except Exception as e:
        return False, f"Failed to load trusted identity: {e}"

    if not anchor.is_hybrid:
        return False, (
            f"Package claims hybrid signatures for {package.did!r} but "
            f"the receiver's trusted identity for that DID is legacy-only. "
            f"Run the rotation ceremony before accepting hybrid packages."
        )

    trusted_vms = anchor.new_verification_methods or []

    kid_to_pub: dict = {}
    trusted_kids_to_mb: dict = {}
    for vm in trusted_vms:
        vm_id = vm.get("id") or ""
        kid = vm_id.rsplit("#", 1)[-1] if "#" in vm_id else vm_id
        mb = vm.get("publicKeyMultibase")
        if not kid or not mb:
            continue
        try:
            suite, pub = multibase_to_public_key(mb)
        except Exception as e:
            logger.warning(f"trusted VM {kid!r} multibase decode failed: {e}")
            continue
        kid_to_pub[kid] = (suite.alg_id, pub)
        trusted_kids_to_mb[kid] = mb

    # Anti-tamper: every VM the package SAYS it was signed under must
    # match (kid + multibase) one of the trusted VMs. A package
    # carrying VMs that don't match the trusted anchor is rejected
    # before any crypto verify — so an attacker can't smuggle their
    # own keys into the receiver's verification path.
    pkg_vms = package.verification_methods or []
    if not pkg_vms:
        return False, (
            "v2 hybrid signatures present but package has no "
            "verification_methods to cross-check against trusted anchor"
        )
    for vm in pkg_vms:
        vm_id = vm.get("id") or ""
        kid = vm_id.rsplit("#", 1)[-1] if "#" in vm_id else vm_id
        mb = vm.get("publicKeyMultibase")
        trusted_mb = trusted_kids_to_mb.get(kid)
        if trusted_mb is None or trusted_mb != mb:
            return False, (
                f"Package verification_method kid={kid!r} does not match "
                f"the receiver's trusted identity for {package.did!r}. "
                f"Package may have been tampered with, or the receiver's "
                f"local identity is stale."
            )

    payload = package.content_hash.encode("utf-8")
    algs_seen: set = set()
    for entry in package.signatures:
        try:
            alg = entry["alg"]
            kid = entry["kid"]
            sig_hex = entry["sig"]
        except (TypeError, KeyError):
            return False, "Malformed signature entry"
        info = kid_to_pub.get(kid)
        if info is None:
            return False, f"No verification method for kid {kid!r}"
        expected_alg, public_key = info
        if expected_alg != alg:
            return False, (
                f"alg/kid mismatch: signature claims {alg!r} but "
                f"verification method {kid!r} uses {expected_alg!r}"
            )
        try:
            sig_bytes = bytes.fromhex(sig_hex)
        except ValueError:
            return False, f"Signature {kid!r} has malformed hex"
        suite = get_suite(alg)
        if not suite.verify(payload, sig_bytes, public_key):
            return False, f"Signature {kid!r} ({alg}) failed crypto verify"
        algs_seen.add(alg)

    required = {ALG_ED25519, ALG_ML_DSA_65}
    if not required.issubset(algs_seen):
        missing = required - algs_seen
        return False, (
            f"Missing required hybrid algs: {sorted(missing)} "
            f"(HYBRID_REQUIRED on identity-package signing)"
        )
    return True, "Signature valid (hybrid)"


def _verify_with_did_document(
    package: AgentIdentityPackage,
    storage_dir: Optional[Path] = None,
) -> Tuple[bool, str]:
    """
    Verify signature using only the public key from DID document.

    This is useful when importing a package from another source where
    we don't have the private key, but we can verify the signature
    using the public key embedded in the DID document.

    Tries two sources for the public key:
    1. Local DID document file ({key_id}.json) if previously imported
    2. Could be extended for DID resolution in the future
    """
    try:
        # The caller has already applied this document's policy
        # (``_receiver_policy``), so only its legacy key is read here.
        did_document = _load_stored_did_document(package.did, storage_dir)
        if did_document is None:
            return False, (
                f"Stored DID document not found for {package.did!r} - "
                f"cannot verify without public key"
            )

        # Extract publicKeyHex from the DID document
        public_keys = did_document.get("publicKey", [])
        if not public_keys:
            return False, "DID document has no publicKey entries"

        public_key_hex = public_keys[0].get("publicKeyHex")
        if not public_key_hex:
            return False, "DID document publicKey entry has no publicKeyHex"

        # Reconstruct EC public key + verify via Secp256k1Suite
        # (Wave 1 sub-PR 5).
        from kestrel_sovereign.security.crypto_suite import (
            ALG_ECDSA_SECP256K1_SHA256, get_suite,
        )
        suite = get_suite(ALG_ECDSA_SECP256K1_SHA256)
        public_key_bytes = bytes.fromhex(public_key_hex)
        public_key = suite.deserialize_public_key(public_key_bytes)

        signature_bytes = bytes.fromhex(package.signature)
        if suite.verify(
            package.content_hash.encode("utf-8"),
            signature_bytes,
            public_key,
        ):
            return True, "Signature valid (verified via DID document)"
        return False, "Invalid signature (DID document verification)"

    except (ValueError, KeyError, IndexError) as e:
        return False, f"DID document parsing failed: {e}"
    except Exception as e:
        return False, f"DID document verification failed: {e}"


async def sign_and_export(
    package: AgentIdentityPackage,
    storage_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
    *,
    replace_existing: bool = False,
) -> str:
    """
    Sign a package and export to JSON.

    Args:
        package: The identity package to sign and export
        storage_dir: Directory containing the agent's keys
        output_path: Optional path to write JSON file
        replace_existing: Explicitly replace an existing generated identity
            export. Replacement is accepted only for an operator-owned regular
            ``identity_*.json`` under a configured data root. Defaults to False.

    Returns:
        JSON string of signed package
    """
    # Sign the package
    signed_package = sign_package(package, storage_dir)

    # Export to JSON
    json_str = signed_package.to_json()

    # Write to file if path provided
    if output_path:
        allowed_roots = configured_identity_export_roots(
            Path.cwd(),
            additional_roots=((storage_dir,) if storage_dir is not None else ()),
        )
        write_protected_identity_export(
            output_path,
            json_str,
            replace_existing=replace_existing,
            allowed_destination_roots=allowed_roots,
            allowed_replacement_roots=allowed_roots,
        )
        logger.info(f"Exported signed package to {output_path}")

    return json_str


def verify_and_load(
    json_str: str,
    storage_dir: Optional[Path] = None,
    require_valid_signature: bool = False,
    allow_unsigned: bool = False,
) -> Tuple[AgentIdentityPackage, bool, str]:
    """
    Load and verify an identity package from JSON.

    Args:
        json_str: JSON string of the package
        storage_dir: Directory containing the agent's keys (for verification)
        require_valid_signature: If True, raise error on invalid signature
        allow_unsigned: If True, treat unsigned packages as valid (for
            development/testing). Defaults to False for security.

    Returns:
        Tuple of (package, is_valid, message)

    Raises:
        VerificationError: If require_valid_signature and signature is invalid
    """
    # Load package
    package = AgentIdentityPackage.from_json(json_str)

    # Verify constitution if present
    if package.constitution_text:
        if not package.verify_constitution():
            if require_valid_signature:
                raise VerificationError("Constitution hash verification failed")
            return package, False, "Constitution hash verification failed"

    # Verify signature if present. Codex P2 catch: hybrid packages
    # carry signatures only on the v2 ``signatures`` array (legacy
    # ``signature`` is empty, because that field can't be made
    # v1-compatible — see sign_package). Detect signed-ness by either
    # of the two carriers; verify_package_signature routes correctly
    # by alg.
    has_signature = bool(package.signature) or bool(package.signatures)
    if has_signature:
        is_valid, message = verify_package_signature(package, storage_dir)
        if not is_valid and require_valid_signature:
            raise VerificationError(message)
        return package, is_valid, message

    # Package is unsigned
    if allow_unsigned:
        return package, True, "Package has no signature (unsigned, allowed)"

    if require_valid_signature:
        raise VerificationError("Package has no signature (unsigned)")

    return package, False, "Package has no signature (unsigned)"


class PackageSigner:
    """
    Context manager for signing packages with a specific key.

    Usage:
        with PackageSigner(agent_did, storage_dir) as signer:
            signed_package = signer.sign(package)
    """

    def __init__(self, agent_did: str, storage_dir: Optional[Path] = None):
        self.agent_did = agent_did
        self.storage_dir = storage_dir
        self._private_key = None

    def __enter__(self):
        from kestrel_sovereign.inception_service import load_kestrel_identity
        key_id = get_key_id(self.agent_did)
        self._private_key, _ = load_kestrel_identity(key_id, self.storage_dir)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._private_key = None
        return False

    def sign(self, package: AgentIdentityPackage) -> AgentIdentityPackage:
        """Sign a package with the loaded key.

        Wave 1 sub-PR 5: routed through Secp256k1Suite (behavior-identical).
        """
        if self._private_key is None:
            raise SigningError("Signer not initialized - use within 'with' block")

        from kestrel_sovereign.security.crypto_suite import (
            ALG_ECDSA_SECP256K1_SHA256, get_suite,
        )

        content_hash = package.compute_content_hash()
        package.content_hash = content_hash

        suite = get_suite(ALG_ECDSA_SECP256K1_SHA256)
        signature = suite.sign(content_hash.encode("utf-8"), self._private_key)
        package.signature = signature.hex()

        return package
