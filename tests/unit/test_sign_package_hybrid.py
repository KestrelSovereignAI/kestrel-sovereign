"""
sign_package / verify_package_signature hybrid-format tests.

Covers:
- Pre-ceremony agent: sign_package writes ``signature`` (v1 hex), no
  ``signatures`` array. verify_package_signature accepts (legacy path).
- Post-ceremony agent: sign_package writes BOTH ``signatures`` (v2
  hybrid array) and ``signature`` (legacy ECDSA fallback).
  verify_package_signature picks the v2 array first.
- Tamper detection on both paths
- Stripping the PQ half from a hybrid signatures array is rejected
  (HYBRID_REQUIRED on identity-package signing)
"""

from __future__ import annotations

import json
import pytest

from kestrel_sovereign.identity.identity_package import AgentIdentityPackage
from kestrel_sovereign.identity.did_web import build_verification_methods
from kestrel_sovereign.identity.rotation_ceremony import run_rotation_ceremony
from kestrel_sovereign.identity.signing import (
    sign_package, verify_package_signature,
)
from kestrel_sovereign.identity.portable_trust import IdentityTrustPolicy
from kestrel_sovereign.identity.succession import (
    SuccessionStatement,
    compute_statement_id,
)
from kestrel_sovereign.inception_service import (
    public_key_to_ethereum_address,
)
from kestrel_sovereign.security.crypto_suite import (
    MLDSA65Suite, Secp256k1Suite, SLHDSASHA2128sSuite,
)
from kestrel_sovereign.security.key_storage import SecureKeyStorage


@pytest.fixture
def kestrel_data_key(monkeypatch):
    monkeypatch.setenv("KESTREL_DATA_KEY", "x" * 32)


@pytest.fixture
def legacy_agent_dir(tmp_path, kestrel_data_key):
    storage = SecureKeyStorage(storage_dir=tmp_path)
    secp = Secp256k1Suite()
    kp = secp.generate_keypair()
    address = public_key_to_ethereum_address(kp.public_key)
    legacy_did = f"did:pkh:eip155:1:{address}"
    key_id = f"kestrel_{address}"
    storage.save_private_key(kp.private_key, key_id)

    from cryptography.hazmat.primitives.serialization import (
        Encoding, PublicFormat,
    )
    pub_hex = kp.public_key.public_bytes(
        encoding=Encoding.X962, format=PublicFormat.UncompressedPoint,
    ).hex()
    did_doc = {
        "@context": "https://w3id.org/did/v1",
        "id": legacy_did,
        "publicKey": [{
            "id": f"{legacy_did}#keys-1",
            "type": "EcdsaSecp256k1VerificationKey2019",
            "controller": legacy_did,
            "publicKeyHex": pub_hex,
        }],
    }
    (tmp_path / f"{key_id}.json").write_text(json.dumps(did_doc, indent=2))
    return tmp_path, key_id, legacy_did, kp


@pytest.fixture
def post_ceremony_agent_dir(post_ceremony_material):
    return (
        post_ceremony_material.storage_dir,
        post_ceremony_material.legacy_key_id,
        post_ceremony_material.legacy_did,
        post_ceremony_material.load_legacy_keypair(),
        post_ceremony_material.new_did,
    )


def _make_package(did: str) -> AgentIdentityPackage:
    return AgentIdentityPackage(
        did=did,
        agent_name="testbot",
        created_at="2026-01-01T00:00:00+00:00",
        constitution_hash="0" * 64,
        constitution_text="ignored for signing test",
        export_timestamp="2026-05-05T12:00:00+00:00",
    )


# ---------------------------------------------------------------------------
# Pre-ceremony: legacy path unchanged
# ---------------------------------------------------------------------------

def test_legacy_agent_signs_v1_only(legacy_agent_dir):
    storage_dir, _, legacy_did, _ = legacy_agent_dir
    pkg = _make_package(legacy_did)
    signed = sign_package(pkg, storage_dir=storage_dir)
    assert signed.signature, "v1 signature must be populated"
    assert not signed.signatures, "legacy agent must not write v2 signatures"
    ok, msg = verify_package_signature(signed, storage_dir=storage_dir)
    assert ok, msg


def test_legacy_agent_remains_verifiable_on_fresh_target(
    legacy_agent_dir, tmp_path,
):
    storage_dir, _, legacy_did, _ = legacy_agent_dir
    signed = sign_package(_make_package(legacy_did), storage_dir=storage_dir)
    target_dir = tmp_path / "empty-legacy-target"
    target_dir.mkdir()
    ok, msg = verify_package_signature(signed, storage_dir=target_dir)
    assert ok, msg
    assert f"trust_root={legacy_did}" in msg


def test_legacy_tamper_detected(legacy_agent_dir):
    storage_dir, _, legacy_did, _ = legacy_agent_dir
    pkg = _make_package(legacy_did)
    signed = sign_package(pkg, storage_dir=storage_dir)
    signed.agent_name = "MALICIOUSLY MODIFIED"
    ok, msg = verify_package_signature(signed, storage_dir=storage_dir)
    assert not ok, msg


# ---------------------------------------------------------------------------
# Post-ceremony: hybrid path
# ---------------------------------------------------------------------------

def test_hybrid_agent_emits_v2_only(post_ceremony_agent_dir):
    """Hybrid packages are v2-only: signatures + verification_methods
    populated, but the legacy v1 ``signature`` field is intentionally
    left empty. The v2 content_hash includes ``verification_methods``,
    so a v1 reader couldn't actually verify a fallback sig anyway —
    a stale signature would just be a footgun."""
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    pkg = _make_package(legacy_did)
    signed = sign_package(pkg, storage_dir=storage_dir)
    assert signed.signature == "", (
        "hybrid agent must NOT populate the legacy .signature field — "
        "it can never verify against v2 canonical bytes"
    )
    assert len(signed.signatures) == 2
    algs = {entry["alg"] for entry in signed.signatures}
    assert algs == {"ed25519", "ml-dsa-65"}
    assert len(signed.verification_methods) == 2


def test_hybrid_round_trip_verifies(post_ceremony_agent_dir):
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    pkg = _make_package(legacy_did)
    signed = sign_package(pkg, storage_dir=storage_dir)
    ok, msg = verify_package_signature(signed, storage_dir=storage_dir)
    assert ok, msg
    assert "hybrid" in msg.lower()


def test_hybrid_package_verifies_on_fresh_target(post_ceremony_agent_dir, tmp_path):
    """A chain-bound export needs no source private custody on target B."""
    storage_dir, _, legacy_did, _, new_did = post_ceremony_agent_dir
    signed = sign_package(_make_package(legacy_did), storage_dir=storage_dir)
    target_dir = tmp_path / "empty-target"
    target_dir.mkdir()

    ok, msg = verify_package_signature(signed, storage_dir=target_dir)

    assert ok, msg
    assert f"trust_root={legacy_did}" in msg
    statement_id = signed.identity_trust["successions"][0]["statement_id"]
    assert statement_id in msg
    assert signed.verification_methods[0]["controller"] == new_did
    serialized = signed.to_json()
    assert "private_key" not in serialized
    assert ".key.enc" not in serialized


def test_portable_hybrid_round_trip_survives_serialization(
    post_ceremony_agent_dir, tmp_path,
):
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    signed = sign_package(_make_package(legacy_did), storage_dir=storage_dir)
    reloaded = AgentIdentityPackage.from_json(signed.to_json())
    target_dir = tmp_path / "new-host"
    target_dir.mkdir()
    ok, msg = verify_package_signature(reloaded, storage_dir=target_dir)
    assert ok, msg


def test_portable_hybrid_revoked_link_fails_closed(
    post_ceremony_agent_dir, tmp_path,
):
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    signed = sign_package(_make_package(legacy_did), storage_dir=storage_dir)
    statement = signed.identity_trust["successions"][0]
    revoked_id = compute_statement_id(SuccessionStatement.from_dict(statement))
    target_dir = tmp_path / "empty-target"
    target_dir.mkdir()

    ok, msg = verify_package_signature(
        signed,
        storage_dir=target_dir,
        trust_policy=IdentityTrustPolicy.create(
            revoked_succession_ids=[revoked_id]
        ),
    )

    assert not ok
    assert "revoked" in msg.lower()


def test_portable_hybrid_wrong_policy_root_fails_closed(
    post_ceremony_agent_dir, tmp_path,
):
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    signed = sign_package(_make_package(legacy_did), storage_dir=storage_dir)
    target_dir = tmp_path / "empty-target"
    target_dir.mkdir()
    ok, msg = verify_package_signature(
        signed,
        storage_dir=target_dir,
        trust_policy=IdentityTrustPolicy.create(
            trusted_root_did="did:pkh:eip155:1:0x0000000000000000000000000000000000000000"
        ),
    )
    assert not ok
    assert "root mismatch" in msg.lower()


def test_portable_hybrid_tampered_chain_fails_closed(
    post_ceremony_agent_dir, tmp_path,
):
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    signed = sign_package(_make_package(legacy_did), storage_dir=storage_dir)
    signed.identity_trust["successions"][0]["reason"] = "attacker rewrite"
    target_dir = tmp_path / "empty-target"
    target_dir.mkdir()
    ok, msg = verify_package_signature(signed, storage_dir=target_dir)
    assert not ok
    assert "content hash mismatch" in msg.lower()


def test_portable_hybrid_substituted_signer_vm_fails_closed(
    post_ceremony_agent_dir, tmp_path,
):
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    signed = sign_package(_make_package(legacy_did), storage_dir=storage_dir)
    attacker = Secp256k1Suite().generate_keypair()
    attacker_vm = build_verification_methods(
        legacy_did, [(Secp256k1Suite(), attacker.public_key)]
    )[0]
    signed.identity_trust["successions"][0][
        "successor_verification_methods"
    ][0]["publicKeyMultibase"] = attacker_vm["publicKeyMultibase"]
    target_dir = tmp_path / "empty-target"
    target_dir.mkdir()
    ok, msg = verify_package_signature(signed, storage_dir=target_dir)
    assert not ok
    assert "content hash mismatch" in msg.lower()


def test_portable_hybrid_malformed_vm_returns_rejection_not_exception(
    post_ceremony_agent_dir, tmp_path,
):
    """Hash-consistent hostile structure must preserve the tuple contract."""
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    signed = sign_package(_make_package(legacy_did), storage_dir=storage_dir)
    signed.verification_methods.append({})
    # An attacker can always recompute this public digest. The stale crypto
    # signatures still cannot verify, but malformed structure must not crash
    # direct verify_package_signature callers before that rejection.
    signed.content_hash = signed.compute_content_hash()
    target_dir = tmp_path / "empty-target"
    target_dir.mkdir()

    ok, msg = verify_package_signature(signed, storage_dir=target_dir)

    assert not ok
    assert "failed closed" in msg.lower()


def test_hybrid_tamper_detected(post_ceremony_agent_dir):
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    pkg = _make_package(legacy_did)
    signed = sign_package(pkg, storage_dir=storage_dir)
    signed.agent_name = "MALICIOUSLY MODIFIED"
    ok, _ = verify_package_signature(signed, storage_dir=storage_dir)
    assert not ok


def test_stripping_pq_half_rejected(post_ceremony_agent_dir):
    """Remove the ml-dsa-65 entry from the v2 signatures array.
    The classical signature still verifies on its own, but the
    HYBRID_REQUIRED rule must reject the stripped payload."""
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    pkg = _make_package(legacy_did)
    signed = sign_package(pkg, storage_dir=storage_dir)
    # Strip the PQ signature
    signed.signatures = [
        s for s in signed.signatures if s["alg"] != "ml-dsa-65"
    ]
    ok, msg = verify_package_signature(signed, storage_dir=storage_dir)
    assert not ok
    assert "ml-dsa-65" in msg or "missing" in msg.lower()


def test_corrupting_one_v2_signature_rejected(post_ceremony_agent_dir):
    """Flip a hex char in one of the two signatures. The other still
    verifies, but verify must reject because every listed sig must
    crypto-verify."""
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    pkg = _make_package(legacy_did)
    signed = sign_package(pkg, storage_dir=storage_dir)
    sig0 = signed.signatures[0]
    sig0["sig"] = (
        ("0" if sig0["sig"][0] != "0" else "1") + sig0["sig"][1:]
    )
    ok, _ = verify_package_signature(signed, storage_dir=storage_dir)
    assert not ok


def test_v2_signature_with_wrong_alg_for_kid_rejected(post_ceremony_agent_dir):
    """Signature claims alg=ed25519 but kid resolves to ml-dsa-65 VM."""
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    pkg = _make_package(legacy_did)
    signed = sign_package(pkg, storage_dir=storage_dir)
    # Swap the algs but keep kids
    signed.signatures[0]["alg"], signed.signatures[1]["alg"] = (
        signed.signatures[1]["alg"], signed.signatures[0]["alg"],
    )
    ok, _ = verify_package_signature(signed, storage_dir=storage_dir)
    assert not ok


# ---------------------------------------------------------------------------
# Synthetic v1-loaded-as-v2 routes to legacy verify (codex P1 catch)
# ---------------------------------------------------------------------------

def test_v1_package_with_synthetic_signatures_array_uses_legacy_verify(
    legacy_agent_dir,
):
    """``AgentIdentityPackage.from_dict`` materializes the legacy v1
    ``signature`` into a synthetic single-entry ``signatures`` array
    tagged ``ecdsa-secp256k1-sha256``. The verifier must NOT route
    that to the hybrid path (which would reject for missing
    verification_methods); it must fall through to the legacy hex
    verifier.
    """
    storage_dir, _, legacy_did, _ = legacy_agent_dir
    pkg = _make_package(legacy_did)
    signed = sign_package(pkg, storage_dir=storage_dir)
    assert signed.signature
    assert not signed.signatures, "legacy agent must produce v1-only"

    # Round-trip through to_dict -> from_dict to materialize the synthetic
    # signatures array (the on-disk path).
    from kestrel_sovereign.identity.identity_package import AgentIdentityPackage
    reloaded = AgentIdentityPackage.from_dict(signed.to_dict())
    # Synthetic v2 array now carries one ecdsa-secp256k1-sha256 entry
    # (or it's empty if the package was emitted as v1; either way, no
    # hybrid algs are present)
    has_hybrid = any(
        s.get("alg") in ("ed25519", "ml-dsa-65")
        for s in reloaded.signatures
    )
    assert not has_hybrid, "v1 reload should not produce hybrid algs"
    ok, msg = verify_package_signature(reloaded, storage_dir=storage_dir)
    assert ok, msg


# ---------------------------------------------------------------------------
# Inconsistent post-ceremony state must NOT silently downgrade to legacy
# ---------------------------------------------------------------------------

def test_attacker_cannot_self_validate_with_own_keys(
    post_ceremony_agent_dir, tmp_path,
):
    """Codex P1 defense: an attacker creates a package claiming the
    victim's DID, embeds their OWN hybrid keys in verification_methods,
    signs with those keys. The receiver must reject because the
    package's keys don't match the receiver's trusted anchor.
    """
    storage_dir, _, victim_did, _, _ = post_ceremony_agent_dir

    # Attacker mints their own legacy + hybrid identity
    from kestrel_sovereign.identity.hybrid_keypair import sign_hybrid

    attacker_dir = tmp_path / "attacker"
    attacker_dir.mkdir()
    secp = Secp256k1Suite()
    attacker_legacy = secp.generate_keypair()
    attacker_address = public_key_to_ethereum_address(attacker_legacy.public_key)
    attacker_did = f"did:pkh:eip155:1:{attacker_address}"
    attacker_legacy_vms = build_verification_methods(
        attacker_did, [(secp, attacker_legacy.public_key)],
    )
    attacker_archival = SLHDSASHA2128sSuite().generate_keypair()
    attacker_result = run_rotation_ceremony(
        predecessor_did=attacker_did,
        predecessor_keypair=attacker_legacy,
        predecessor_kid=attacker_legacy_vms[0]["id"].rsplit("#", 1)[-1],
        predecessor_verification_methods=attacker_legacy_vms,
        new_did_domain="evil.example",
        new_did_slug="impersonator",
        reason="attacker forge",
        archival_keypair=attacker_archival,
    )

    # Attacker forges a package claiming victim_did, embeds the
    # attacker's hybrid VMs, signs with the attacker's hybrid keys.
    forged = _make_package(victim_did)
    forged.verification_methods = list(
        attacker_result.new_identity.did_document["verificationMethod"]
    )
    forged.content_hash = forged.compute_content_hash()
    classical_kid = forged.verification_methods[0]["id"].rsplit("#", 1)[-1]
    pq_kid = forged.verification_methods[1]["id"].rsplit("#", 1)[-1]
    forged.signatures = sign_hybrid(
        forged.content_hash.encode("utf-8"),
        attacker_result.new_identity.keypair,
        classical_kid=classical_kid,
        pq_kid=pq_kid,
    )

    # Receiver tries to verify against the VICTIM's storage_dir
    # (the trusted anchor for victim_did). Must reject — the forged
    # package's keys don't match the receiver's trusted identity.
    ok, msg = verify_package_signature(forged, storage_dir=storage_dir)
    assert not ok
    assert (
        "trusted" in msg.lower()
        or "match" in msg.lower()
        or "tamper" in msg.lower()
    )


def test_corrupt_succession_state_does_not_silently_downgrade(
    post_ceremony_agent_dir,
):
    """If the agent has a succession statement on disk but the hybrid
    private keys are missing, the loader raises RuntimeIdentityError.
    sign_package must propagate that — silently emitting legacy
    ECDSA signatures for an agent that should be hybrid-only would
    mask a security-critical key-state problem.
    """
    storage_dir, _, legacy_did, _, _ = post_ceremony_agent_dir
    # Delete the hybrid PQ key — the succession statement still
    # references the new identity
    (storage_dir / "testbot_mldsa65.bytes.enc").unlink()

    pkg = _make_package(legacy_did)
    with pytest.raises(Exception) as excinfo:
        sign_package(pkg, storage_dir=storage_dir)
    msg = str(excinfo.value)
    # Either RuntimeIdentityError directly or wrapped in SigningError —
    # the important property is "did not silently downgrade"
    assert "hybrid" in msg.lower() or "succession" in msg.lower() or "missing" in msg.lower()


# ---------------------------------------------------------------------------
# A legacy-only signature cannot downgrade a hybrid identity
# ---------------------------------------------------------------------------
#
# The holder of a pre-rotation classical key can still produce a valid
# legacy signature. Which policy applies must come from the keys the
# receiver trusts, never from the package's choice to leave out its
# ``signatures``.

def _legacy_signed(package: AgentIdentityPackage, keypair) -> AgentIdentityPackage:
    package.content_hash = package.compute_content_hash()
    package.signature = Secp256k1Suite().sign(
        package.content_hash.encode("utf-8"), keypair.private_key,
    ).hex()
    return package


def test_legacy_only_package_refused_by_a_hybrid_local_anchor(
    post_ceremony_agent_dir,
):
    storage_dir, _, legacy_did, legacy_kp, _ = post_ceremony_agent_dir
    forged = _legacy_signed(_make_package(legacy_did), legacy_kp)

    ok, msg = verify_package_signature(forged, storage_dir=storage_dir)

    assert not ok
    assert "legacy-only signature is refused" in msg
    assert "re-export it from the live agent" in msg


def _did_document_with(legacy_did, legacy_kp, extra_vms):
    from cryptography.hazmat.primitives.serialization import (
        Encoding, PublicFormat,
    )
    return {
        "id": legacy_did,
        "publicKey": [{
            "id": f"{legacy_did}#keys-1",
            "type": "EcdsaSecp256k1VerificationKey2019",
            "controller": legacy_did,
            "publicKeyHex": legacy_kp.public_key.public_bytes(
                encoding=Encoding.X962, format=PublicFormat.UncompressedPoint,
            ).hex(),
        }],
        "verificationMethod": extra_vms,
    }


def test_legacy_only_package_refused_by_a_hybrid_did_document(
    legacy_agent_dir, tmp_path,
):
    """A receiver that imported the agent's post-rotation DID document holds
    its post-quantum key; the document's classical ``publicKey`` alone is
    not enough."""
    _, key_id, legacy_did, legacy_kp = legacy_agent_dir
    target = tmp_path / "receiver"
    target.mkdir()
    pq = MLDSA65Suite()
    (target / f"{key_id}.json").write_text(json.dumps(_did_document_with(
        legacy_did, legacy_kp,
        build_verification_methods(
            legacy_did, [(pq, pq.generate_keypair().public_key)],
        ),
    )))
    forged = _legacy_signed(_make_package(legacy_did), legacy_kp)

    ok, msg = verify_package_signature(forged, storage_dir=target)

    assert not ok
    assert "legacy-only signature is refused" in msg
    assert "re-export it from the live agent" in msg


def test_legacy_only_package_still_verifies_against_a_legacy_did_document(
    legacy_agent_dir, tmp_path,
):
    _, key_id, legacy_did, legacy_kp = legacy_agent_dir
    target = tmp_path / "receiver"
    target.mkdir()
    (target / f"{key_id}.json").write_text(json.dumps(
        _did_document_with(legacy_did, legacy_kp, []),
    ))
    package = _legacy_signed(_make_package(legacy_did), legacy_kp)

    ok, msg = verify_package_signature(package, storage_dir=target)

    assert ok, msg
    assert "DID document" in msg


def _backdated_forgery(post_ceremony_agent_dir, extra_signatures=()):
    """A package dated before the rotation and signed by the old classical
    key alone, naming that key as the production ceremony does (``key-1``)
    in a ``signatures`` entry."""
    from kestrel_sovereign.identity.portable_trust import (
        build_identity_trust_bundle,
    )
    from kestrel_sovereign.identity.signing import _load_local_identity_for_did

    storage_dir, _, legacy_did, legacy_kp, _ = post_ceremony_agent_dir
    bundle = build_identity_trust_bundle(
        _load_local_identity_for_did(legacy_did, storage_dir)
    )
    assert bundle["successions"], "the fixture identity must be rotated"
    rotated_at = bundle["successions"][-1]["effective_from"]
    package = _make_package(legacy_did)
    package.export_timestamp = "1999-06-01T00:00:00+00:00"
    assert package.export_timestamp < rotated_at
    package.verification_methods = bundle["root_verification_methods"]
    package.identity_trust = bundle
    forged = _legacy_signed(package, legacy_kp)
    # Name the root's classical key as the production ceremony does
    # (``key-1``), in a ``signatures`` entry with no hybrid algorithm.
    root_kid = bundle["root_verification_methods"][0]["id"].rsplit("#", 1)[-1]
    forged.signatures = [{
        "alg": "ecdsa-secp256k1-sha256", "kid": root_kid, "sig": forged.signature,
    }, *extra_signatures]
    return forged


def test_backdated_legacy_package_refused_when_the_chain_head_is_hybrid(
    post_ceremony_agent_dir, tmp_path,
):
    """``export_timestamp`` is chosen by the signer. Dated before the
    rotation, the package resolves to the legacy root as its active
    identity. The policy comes from the chain's head, so that backdating
    gains nothing."""
    forged = _backdated_forgery(post_ceremony_agent_dir)
    fresh = tmp_path / "fresh-target"
    fresh.mkdir()

    ok, msg = verify_package_signature(forged, storage_dir=fresh)

    assert not ok, msg
    assert "legacy-only signature is refused" in msg
    assert "re-export it from the live agent" in msg


def test_backdated_package_with_a_junk_post_quantum_entry_is_refused(
    post_ceremony_agent_dir, tmp_path,
):
    """A junk post-quantum entry beside the classical signature gets the
    package past the classical-only check. The verifier must still apply
    the head's policy and discard the junk."""
    forged = _backdated_forgery(
        post_ceremony_agent_dir,
        extra_signatures=[{"alg": "ml-dsa-65", "kid": "key-2", "sig": "00"}],
    )
    fresh = tmp_path / "fresh-target"
    fresh.mkdir()

    ok, msg = verify_package_signature(forged, storage_dir=fresh)

    assert not ok, msg
    assert "Portable trust verification failed" in msg


def _chainless_forgery_for_a_hybrid_stored_document(legacy_agent_dir, tmp_path):
    """A legacy-signed package carrying a portable bundle with no chain,
    sent to a receiver whose stored DID document holds a post-quantum key
    and which has no local identity."""
    from kestrel_sovereign.identity.portable_trust import (
        build_identity_trust_bundle,
    )
    from kestrel_sovereign.identity.signing import _load_local_identity_for_did

    storage_dir, key_id, legacy_did, legacy_kp = legacy_agent_dir
    bundle = build_identity_trust_bundle(
        _load_local_identity_for_did(legacy_did, storage_dir)
    )
    assert bundle["successions"] == []
    target = tmp_path / "receiver"
    target.mkdir()
    pq = MLDSA65Suite()
    (target / f"{key_id}.json").write_text(json.dumps(_did_document_with(
        legacy_did, legacy_kp,
        build_verification_methods(
            legacy_did, [(pq, pq.generate_keypair().public_key)],
        ),
    )))
    package = _make_package(legacy_did)
    package.verification_methods = bundle["root_verification_methods"]
    package.identity_trust = bundle
    return _legacy_signed(package, legacy_kp), target


def test_a_hybrid_stored_did_document_is_final_for_a_portable_legacy_package(
    legacy_agent_dir, tmp_path,
):
    """A refusal from the receiver's own evidence is final. The package's
    portable bundle, whose self-certifying root would accept it, is never
    consulted."""
    forged, target = _chainless_forgery_for_a_hybrid_stored_document(
        legacy_agent_dir, tmp_path,
    )

    ok, msg = verify_package_signature(forged, storage_dir=target)

    assert not ok, msg
    assert "legacy-only signature is refused" in msg
    assert "stored DID document" in msg


def test_a_hybrid_stored_did_document_sets_the_portable_floor(
    legacy_agent_dir, tmp_path,
):
    """A junk post-quantum entry routes the same forgery to the hybrid path,
    which falls back to the portable verifier. The stored document's policy
    still applies there, so the junk is discarded and the classical
    signature alone is not enough."""
    forged, target = _chainless_forgery_for_a_hybrid_stored_document(
        legacy_agent_dir, tmp_path,
    )
    forged.signatures = [
        {"alg": "ecdsa-secp256k1-sha256", "kid": "keys-1", "sig": forged.signature},
        {"alg": "ml-dsa-65", "kid": "keys-2", "sig": "00"},
    ]

    ok, msg = verify_package_signature(forged, storage_dir=target)

    assert not ok, msg
    assert "Portable trust verification failed" in msg
