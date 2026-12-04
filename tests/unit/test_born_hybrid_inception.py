"""
Born-hybrid inception (#2397): new agents mint a hybrid did:web identity
(Ed25519 + ML-DSA-65) by default — no classical secp256k1 key ever exists.

Covers the full birth-to-boot loop:

- inception writes hybrid keys + <slug>_did.json, no legacy material
- runtime loader loads the agent WITHOUT a legacy key id
- the loaded identity signs and verifies hybrid artifacts
- fail-loud contracts: missing domain, missing KESTREL_DATA_KEY
- the classical did:pkh path remains available as an explicit opt-out
"""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from kestrel_sovereign.inception_service import (
    DID_WEB_DOMAIN_ENV,
    IDENTITY_METHOD_ENV,
    create_kestrel_identity_async,
    generate_born_hybrid_identity,
    resolve_identity_method,
    save_born_hybrid_identity,
    slugify_agent_name,
)
from kestrel_sovereign.identity.runtime_identity import (
    IdentityReadinessError,
    RuntimeIdentityError,
    load_agent_identity,
)

# These tests exercise identity minting, not constitution sourcing. Pass None
# so inception anchors the packaged governing source (config.CONSTITUTION_PATH)
# — the exact bytes the periodic integrity audit recomputes. Passing the docs
# copy is now correctly refused as a non-authoritative override (#2463).
CONSTITUTION = None
TEST_DOMAIN = "agents.kestrel-sovereign.test"
TEST_DATA_KEY = "test-master-key-for-encryption-32chars!"


@pytest.fixture
def hybrid_env(monkeypatch):
    """Environment a born-hybrid mint requires: encrypted key storage
    and a did:web domain."""
    monkeypatch.setenv("KESTREL_DATA_KEY", TEST_DATA_KEY)
    monkeypatch.setenv(DID_WEB_DOMAIN_ENV, TEST_DOMAIN)
    monkeypatch.delenv(IDENTITY_METHOD_ENV, raising=False)


def _construct_runtime_agent(did: str, storage_dir: Path):
    """Construct through the production identity-readiness boundary."""
    from kestrel_sovereign.kestrel_agent import KestrelAgent

    return KestrelAgent(
        did=did,
        storage_path=str(storage_dir / "kestrel_prime.db"),
        llm_service=MagicMock(),
    )


# ---------------------------------------------------------------------------
# Method + slug resolution
# ---------------------------------------------------------------------------

def test_default_method_is_did_web(monkeypatch):
    monkeypatch.delenv(IDENTITY_METHOD_ENV, raising=False)
    assert resolve_identity_method() == "did:web"
    assert resolve_identity_method("did:pkh") == "did:pkh"
    monkeypatch.setenv(IDENTITY_METHOD_ENV, "did:pkh")
    assert resolve_identity_method() == "did:pkh"
    # Param wins over env
    assert resolve_identity_method("did:web") == "did:web"


@pytest.mark.parametrize("legacy_custody", [False, True])
def test_repeated_hybrid_save_preserves_existing_identity(tmp_path, hybrid_env, legacy_custody):
    from kestrel_sovereign.identity.sealed_export import agent_kem_key_paths

    slug = "existing"
    document, original, archival = generate_born_hybrid_identity(TEST_DOMAIN, slug)
    save_born_hybrid_identity(document, original, archival, slug, tmp_path)
    if legacy_custody:
        for path in agent_kem_key_paths(tmp_path, slug):
            path.unlink()
        document.pop("keyAgreement")
        (tmp_path / f"{slug}_did.json").write_text(json.dumps(document), encoding="utf-8")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    new_document, replacement, new_archival = generate_born_hybrid_identity(TEST_DOMAIN, slug)

    with pytest.raises(FileExistsError, match="previous identity key namespace"):
        save_born_hybrid_identity(new_document, replacement, new_archival, slug, tmp_path)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_unknown_method_rejected():
    with pytest.raises(ValueError, match="Unknown identity method"):
        resolve_identity_method("did:ethr")


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Emma", "emma"),
        ("Eldercare Companion", "eldercare-companion"),
        ("Kestrel-Test-001", "kestrel-test-001"),
        ("  spaced   out  ", "spaced-out"),
    ],
)
def test_slugify_agent_name(name, expected):
    assert slugify_agent_name(name) == expected


def test_slugify_rejects_empty():
    with pytest.raises(ValueError, match="empty did:web slug"):
        slugify_agent_name("!!!")


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_slug", ["Upper", "a/b", "a.b", "a%b", "", "a_b"])
async def test_explicit_slug_validated_before_any_disk_writes(tmp_path, hybrid_env, bad_slug):
    """An explicit did_web_slug is a DID segment, a filename prefix, AND a
    key-storage id — reject anything outside [a-z0-9-] before touching disk."""
    with pytest.raises(ValueError, match="did_web_slug"):
        await create_kestrel_identity_async(
            str(tmp_path), CONSTITUTION, agent_name="Slugtest",
            did_web_slug=bad_slug,
        )
    assert not (tmp_path / "kestrel_prime.db").exists()
    assert not list(tmp_path.glob("*.enc"))


@pytest.mark.asyncio
async def test_invalid_identity_method_leaves_no_db(tmp_path, hybrid_env):
    with pytest.raises(ValueError, match="Unknown identity method"):
        await create_kestrel_identity_async(
            str(tmp_path), CONSTITUTION, agent_name="Badmethod",
            identity_method="did:ethr",
        )
    assert not (tmp_path / "kestrel_prime.db").exists()


@pytest.mark.asyncio
async def test_genesis_rejection_cleans_born_hybrid_keys_and_db(
    tmp_path, hybrid_env
):
    """Risk level 3 rolls back the born-hybrid custody and DID artifacts."""

    async def reject(_prompt):
        return {"risk_level": 3, "reasoning": "Rejected hybrid fixture."}

    with pytest.raises(ValueError, match="Risk Level: 3"):
        await create_kestrel_identity_async(
            str(tmp_path),
            CONSTITUTION,
            agent_name="Rejected Hybrid",
            did_web_slug="rejected-hybrid",
            genesis_auditor=reject,
            genesis_audit_provenance="test:hybrid_risk3",
        )

    assert not (tmp_path / "kestrel_prime.db").exists()
    assert list(tmp_path.glob("rejected-hybrid*")) == []


# ---------------------------------------------------------------------------
# Birth: inception mints born-hybrid by default
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_inception_defaults_to_born_hybrid(tmp_path, hybrid_env):
    creds = await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Testbird",
    )

    # Derived slugs carry an entropy suffix (names aren't unique across
    # a domain); the DID prefix is deterministic.
    assert creds.agent_did.startswith(f"did:web:{TEST_DOMAIN}:testbird-")
    slug = creds.agent_did.rsplit(":", 1)[-1]

    # Hybrid material on disk, encrypted
    assert (tmp_path / f"{slug}_ed25519.key.enc").exists()
    assert (tmp_path / f"{slug}_mldsa65.bytes.enc").exists()
    assert (tmp_path / f"{slug}_archival_slhdsa.bytes.enc").exists()
    assert (tmp_path / f"{slug}_archival_slhdsa_pub.bytes.enc").exists()

    # DID document stored locally, publishable verbatim
    doc = json.loads((tmp_path / f"{slug}_did.json").read_text())
    assert doc["id"] == creds.agent_did
    vm_types = {vm["type"] for vm in doc["verificationMethod"]}
    assert vm_types == {"Multikey"}
    assert len(doc["verificationMethod"]) == 2  # Ed25519 + ML-DSA-65
    from kestrel_sovereign.identity.sealed_export import (
        load_agent_kem_keypair, recipient_keys_from_did_document,
    )

    recipient = recipient_keys_from_did_document(doc)
    custody = load_agent_kem_keypair(slug, tmp_path)
    assert recipient.classical_public_key.public_bytes_raw() == custody.classical.public_key.public_bytes_raw()
    assert recipient.pq_public_key == custody.pq.public_key

    # NO classical material — the whole point
    assert not list(tmp_path.glob("kestrel_0x*"))
    assert not list(tmp_path.glob("*.pem"))
    assert not (tmp_path / "successions").exists()


@pytest.mark.asyncio
async def test_derived_slugs_are_unique_across_inceptions(tmp_path, hybrid_env):
    """Same agent name twice under one domain must NOT mint the same DID
    (a did:web URI is a public trust anchor — codex round 4 P1)."""
    a = await create_kestrel_identity_async(
        str(tmp_path / "a"), CONSTITUTION, agent_name="Kestrel Agent",
    )
    b = await create_kestrel_identity_async(
        str(tmp_path / "b"), CONSTITUTION, agent_name="Kestrel Agent",
    )
    assert a.agent_did != b.agent_did


@pytest.mark.asyncio
async def test_explicit_slug_used_verbatim(tmp_path, hybrid_env):
    creds = await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Emma", did_web_slug="emma",
    )
    assert creds.agent_did == f"did:web:{TEST_DOMAIN}:emma"
    assert (tmp_path / "emma_did.json").exists()


@pytest.mark.asyncio
async def test_born_hybrid_agent_loads_and_signs(tmp_path, hybrid_env):
    creds = await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Signer Bird",
    )

    ident = load_agent_identity(None, storage_dir=tmp_path)
    assert ident.is_hybrid
    assert ident.is_born_hybrid
    assert ident.legacy_did is None
    assert ident.legacy_keypair is None
    assert ident.signing_did == creds.agent_did
    assert ident.succession_statement is None
    assert ident.archival_keypair is not None

    from kestrel_sovereign.identity.hybrid_keypair import sign_hybrid, verify_hybrid
    probe = b"born-hybrid-first-artifact"
    sigs = sign_hybrid(probe, ident.hybrid_keypair)
    result = verify_hybrid(probe, sigs, ident.new_verification_methods)
    assert result.ok, result.reason


def test_runtime_construction_before_identity_material_exists(tmp_path):
    """No documents or keys is the supported pre-inception state."""
    agent = _construct_runtime_agent(
        f"did:web:{TEST_DOMAIN}:not-incepted-yet",
        tmp_path,
    )
    assert agent.identity is None
    assert agent.is_hybrid is False


@pytest.mark.asyncio
async def test_runtime_wrong_key_blocks_then_same_home_recovers(
    tmp_path,
    hybrid_env,
    monkeypatch,
):
    """Real encrypted identity never downgrades and needs no reinception."""
    creds = await create_kestrel_identity_async(
        str(tmp_path),
        CONSTITUTION,
        agent_name="Custody Bird",
    )
    original_docs = sorted(path.name for path in tmp_path.glob("*_did.json"))

    monkeypatch.setenv(
        "KESTREL_DATA_KEY",
        "wrong-master-key-that-must-not-appear-in-errors",
    )
    with pytest.raises(IdentityReadinessError) as exc_info:
        _construct_runtime_agent(creds.agent_did, tmp_path)

    error = exc_info.value
    assert error.failure == "custody"
    assert error.error_code == "identity_custody"
    assert str(tmp_path) not in str(error)
    assert "wrong-master-key" not in str(error)

    monkeypatch.setenv("KESTREL_DATA_KEY", TEST_DATA_KEY)
    recovered = _construct_runtime_agent(creds.agent_did, tmp_path)
    assert recovered.identity is not None
    assert recovered.is_hybrid is True
    assert recovered.signing_did == creds.agent_did
    assert sorted(path.name for path in tmp_path.glob("*_did.json")) == original_docs

    with pytest.raises(IdentityReadinessError) as mismatch:
        _construct_runtime_agent(
            f"did:web:{TEST_DOMAIN}:different-agent",
            tmp_path,
        )
    assert mismatch.value.failure == "binding"


@pytest.mark.asyncio
async def test_runtime_refuses_real_identity_missing_pq_half(tmp_path, hybrid_env):
    creds = await create_kestrel_identity_async(
        str(tmp_path),
        CONSTITUTION,
        agent_name="Partial Runtime Bird",
    )
    next(tmp_path.glob("*_mldsa65.bytes.enc")).unlink()

    with pytest.raises(IdentityReadinessError) as exc_info:
        _construct_runtime_agent(creds.agent_did, tmp_path)

    assert exc_info.value.failure == "integrity"
    assert exc_info.value.error_code == "identity_integrity"


@pytest.mark.asyncio
async def test_runtime_refuses_hybrid_key_not_bound_to_did(tmp_path, hybrid_env):
    """A valid but foreign public half makes the package malformed."""
    creds = await create_kestrel_identity_async(
        str(tmp_path),
        CONSTITUTION,
        agent_name="Misbound Runtime Bird",
    )
    did_path = next(tmp_path.glob("*_did.json"))
    did_document = json.loads(did_path.read_text())

    from kestrel_sovereign.security.crypto_suite import Ed25519Suite
    from kestrel_sovereign.security.multikey import public_key_to_multibase

    replacement = Ed25519Suite().generate_keypair()
    did_document["verificationMethod"][0]["publicKeyMultibase"] = (
        public_key_to_multibase(Ed25519Suite(), replacement.public_key)
    )
    did_path.write_text(json.dumps(did_document))

    with pytest.raises(IdentityReadinessError) as exc_info:
        _construct_runtime_agent(creds.agent_did, tmp_path)

    assert exc_info.value.failure == "integrity"


@pytest.mark.asyncio
async def test_child_did_document_carries_controller(tmp_path, hybrid_env):
    await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Chick",
        parent_did=f"did:web:{TEST_DOMAIN}:parent",
    )
    docs = list(tmp_path.glob("*_did.json"))
    assert len(docs) == 1
    doc = json.loads(docs[0].read_text())
    assert doc["controller"] == f"did:web:{TEST_DOMAIN}:parent"


# ---------------------------------------------------------------------------
# Fail-loud contracts
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_missing_domain_fails_loud_and_cleans_up(tmp_path, monkeypatch):
    monkeypatch.setenv("KESTREL_DATA_KEY", TEST_DATA_KEY)
    monkeypatch.delenv(DID_WEB_DOMAIN_ENV, raising=False)
    monkeypatch.delenv(IDENTITY_METHOD_ENV, raising=False)

    with pytest.raises(ValueError, match=DID_WEB_DOMAIN_ENV):
        await create_kestrel_identity_async(
            str(tmp_path), CONSTITUTION, agent_name="Nodomain",
        )
    # No half-born agent left behind
    assert not (tmp_path / "kestrel_prime.db").exists()
    assert not list(tmp_path.glob("nodomain*"))


@pytest.mark.asyncio
async def test_missing_data_key_fails_loud_no_plaintext_pq(tmp_path, monkeypatch):
    monkeypatch.delenv("KESTREL_DATA_KEY", raising=False)
    monkeypatch.setenv(DID_WEB_DOMAIN_ENV, TEST_DOMAIN)
    monkeypatch.delenv(IDENTITY_METHOD_ENV, raising=False)

    from kestrel_sovereign.security.key_storage import MasterKeyNotConfiguredError
    with pytest.raises(MasterKeyNotConfiguredError, match="KESTREL_DATA_KEY"):
        await create_kestrel_identity_async(
            str(tmp_path), CONSTITUTION, agent_name="Nokey",
        )
    # Nothing secret written in plaintext, no partial key material
    assert not list(tmp_path.glob("nokey*"))
    assert not (tmp_path / "kestrel_prime.db").exists()


# ---------------------------------------------------------------------------
# Classical opt-out unchanged
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_did_pkh_opt_out_still_mints_classical(tmp_path, monkeypatch):
    monkeypatch.setenv("KESTREL_DATA_KEY", TEST_DATA_KEY)
    monkeypatch.delenv(DID_WEB_DOMAIN_ENV, raising=False)

    creds = await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Classic",
        identity_method="did:pkh",
    )
    assert creds.agent_did.startswith("did:pkh:eip155:1:0x")
    assert list(tmp_path.glob("kestrel_0x*.key.enc"))
    assert list(tmp_path.glob("kestrel_0x*.json"))
    assert not list(tmp_path.glob("*_did.json"))

    key_id = sorted(tmp_path.glob("kestrel_0x*.json"))[0].stem
    ident = load_agent_identity(key_id, storage_dir=tmp_path)
    assert not ident.is_hybrid
    assert ident.legacy_did == creds.agent_did


# ---------------------------------------------------------------------------
# Loader edge states
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_loader_refuses_mixed_born_hybrid_and_succession(tmp_path, hybrid_env):
    await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Mixed",
    )
    (tmp_path / "successions").mkdir()
    (tmp_path / "successions" / "mixed.json").write_text("{}")

    with pytest.raises(RuntimeIdentityError, match="BOTH"):
        load_agent_identity(None, storage_dir=tmp_path)


def test_loader_no_material_raises_file_not_found(tmp_path, monkeypatch):
    monkeypatch.setenv("KESTREL_DATA_KEY", TEST_DATA_KEY)
    with pytest.raises(FileNotFoundError, match="no identity material"):
        load_agent_identity(None, storage_dir=tmp_path)


@pytest.mark.asyncio
async def test_loader_refuses_incomplete_born_hybrid(tmp_path, hybrid_env):
    await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Partial",
    )
    next(tmp_path.glob("*_mldsa65.bytes.enc")).unlink()
    with pytest.raises(RuntimeIdentityError, match="mldsa65"):
        load_agent_identity(None, storage_dir=tmp_path)


# ---------------------------------------------------------------------------
# Re-inception must not clobber an existing identity (codex P2)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_reinception_refuses_to_overwrite_keys_without_force(tmp_path, hybrid_env):
    await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Keeper",
    )
    with pytest.raises(FileExistsError):
        await create_kestrel_identity_async(
            str(tmp_path), CONSTITUTION, agent_name="Keeper",
        )


@pytest.mark.asyncio
async def test_reinception_with_force_backs_up_old_keys(tmp_path, hybrid_env):
    old = await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Reborn",
    )
    old_slug = old.agent_did.rsplit(":", 1)[-1]
    old_key = (tmp_path / f"{old_slug}_ed25519.key.enc").read_bytes()

    new = await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Reborn", force=True,
    )
    new_slug = new.agent_did.rsplit(":", 1)[-1]
    # Fresh identity in place, prior keys recoverable from backups, and
    # exactly ONE live DID document (the loader refuses ambiguity)
    assert (tmp_path / f"{new_slug}_ed25519.key.enc").exists()
    assert [d.name for d in tmp_path.glob("*_did.json")] == [f"{new_slug}_did.json"]
    backups = list(tmp_path.glob(f"{old_slug}_ed25519.key.enc.backup-*"))
    assert backups, "expected the prior classical key to be backed up"
    assert backups[0].read_bytes() == old_key
    assert list(tmp_path.glob(f"{old_slug}_mldsa65.bytes.enc.backup-*"))
    # And the new agent actually loads
    ident = load_agent_identity(None, storage_dir=tmp_path)
    assert ident.new_did == new.agent_did


# ---------------------------------------------------------------------------
# Spawn mandates from a born-hybrid parent (codex P1)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sign_mandate_with_born_hybrid_parent_no_legacy_key(tmp_path, hybrid_env):
    from kestrel_sovereign.spawn.mandate import SpawnMandate, sign_mandate, verify_mandate

    creds = await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Parentbird",
    )
    parent = load_agent_identity(None, storage_dir=tmp_path)
    assert parent.legacy_keypair is None

    mandate = SpawnMandate(
        parent_did=creds.agent_did, purpose="hatch a helper",
        ttl_seconds=3600, max_child_depth=1,
    )
    sign_mandate(mandate, None, parent_identity=parent)
    assert mandate.parent_signature and mandate.parent_signature.startswith("hybrid:")
    assert verify_mandate(mandate, None, parent_identity=parent)


@pytest.mark.asyncio
async def test_malformed_domain_cleans_up_db(tmp_path, monkeypatch):
    monkeypatch.setenv("KESTREL_DATA_KEY", TEST_DATA_KEY)
    monkeypatch.setenv(DID_WEB_DOMAIN_ENV, "https://agents.example.com")  # scheme = malformed
    monkeypatch.delenv(IDENTITY_METHOD_ENV, raising=False)

    with pytest.raises(Exception):
        await create_kestrel_identity_async(
            str(tmp_path), CONSTITUTION, agent_name="Baddomain",
        )
    # No half-created database left behind — a retry must not need force=True
    assert not (tmp_path / "kestrel_prime.db").exists()


@pytest.mark.asyncio
async def test_identity_package_sign_verify_roundtrip_born_hybrid(tmp_path, hybrid_env):
    """A born-hybrid agent can produce and verify a signed identity
    package (codex round-2 P2: signing used to anchor via the legacy
    key id, which cannot parse did:web)."""
    from kestrel_sovereign.identity.identity_package import AgentIdentityPackage
    from kestrel_sovereign.identity.signing import (
        sign_package, verify_package_signature,
    )

    creds = await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Exporter",
    )
    package = AgentIdentityPackage(
        did=creds.agent_did, agent_name="Exporter",
        created_at="2026-07-11T00:00:00Z",
        constitution_hash="abc123", constitution_text="# Test",
    )
    signed = sign_package(package, storage_dir=tmp_path)
    assert signed.signatures, "expected v2 hybrid signatures"
    algs = {s["alg"] for s in signed.signatures}
    assert algs == {"ed25519", "ml-dsa-65"}

    ok, msg = verify_package_signature(signed, storage_dir=tmp_path)
    assert ok, msg


@pytest.mark.asyncio
async def test_identity_package_verify_rejects_wrong_local_agent(tmp_path, hybrid_env):
    """The local trust anchor must BE the package's DID — a dir holding a
    different born-hybrid agent cannot anchor someone else's package."""
    from kestrel_sovereign.identity.identity_package import AgentIdentityPackage
    from kestrel_sovereign.identity.signing import (
        sign_package, verify_package_signature,
    )

    creds = await create_kestrel_identity_async(
        str(tmp_path), CONSTITUTION, agent_name="Realbird",
    )
    other_dir = tmp_path / "other-agent"
    other_dir.mkdir()
    await create_kestrel_identity_async(
        str(other_dir), CONSTITUTION, agent_name="Otherbird",
    )

    package = AgentIdentityPackage(
        did=creds.agent_did, agent_name="Realbird",
        created_at="2026-07-11T00:00:00Z",
        constitution_hash="abc123", constitution_text="# Test",
    )
    signed = sign_package(package, storage_dir=tmp_path)
    ok, msg = verify_package_signature(signed, storage_dir=other_dir)
    assert not ok
    assert "custody" in msg or "not" in msg


@pytest.mark.asyncio
async def test_born_hybrid_portable_verify_requires_receiver_key_pin(
    tmp_path, hybrid_env,
):
    """A package-declared did:web document is evidence, not authority."""
    from kestrel_sovereign.identity.identity_package import AgentIdentityPackage
    from kestrel_sovereign.identity.portable_trust import IdentityTrustPolicy
    from kestrel_sovereign.identity.signing import (
        sign_package, verify_package_signature,
    )

    source_dir = tmp_path / "source"
    target_dir = tmp_path / "fresh-target"
    source_dir.mkdir()
    target_dir.mkdir()
    creds = await create_kestrel_identity_async(
        str(source_dir), CONSTITUTION, agent_name="Pinnedbird",
    )
    package = AgentIdentityPackage(
        did=creds.agent_did,
        agent_name="Pinnedbird",
        created_at="2026-07-11T00:00:00Z",
        constitution_hash="abc123",
        constitution_text="# Test",
    )
    signed = sign_package(package, storage_dir=source_dir)

    ok, msg = verify_package_signature(signed, storage_dir=target_dir)
    assert not ok
    assert "self-declared" in msg

    policy = IdentityTrustPolicy.create(
        trusted_root_did=creds.agent_did,
        trusted_root_verification_methods=signed.identity_trust[
            "root_verification_methods"
        ],
    )
    ok, msg = verify_package_signature(
        signed, storage_dir=target_dir, trust_policy=policy
    )
    assert ok, msg
    assert f"trust_root={creds.agent_did}" in msg


@pytest.mark.asyncio
async def test_born_hybrid_portable_verify_rejects_substituted_policy_pin(
    tmp_path, hybrid_env,
):
    from kestrel_sovereign.identity.hybrid_keypair import generate_hybrid_keypair
    from kestrel_sovereign.identity.did_web import build_verification_methods
    from kestrel_sovereign.identity.identity_package import AgentIdentityPackage
    from kestrel_sovereign.identity.portable_trust import IdentityTrustPolicy
    from kestrel_sovereign.identity.signing import sign_package, verify_package_signature
    from kestrel_sovereign.security.crypto_suite import get_suite

    source_dir = tmp_path / "source"
    target_dir = tmp_path / "fresh-target"
    source_dir.mkdir()
    target_dir.mkdir()
    creds = await create_kestrel_identity_async(
        str(source_dir), CONSTITUTION, agent_name="Pinnedbird",
    )
    signed = sign_package(
        AgentIdentityPackage(
            did=creds.agent_did,
            agent_name="Pinnedbird",
            created_at="2026-07-11T00:00:00Z",
            constitution_hash="abc123",
            constitution_text="# Test",
        ),
        storage_dir=source_dir,
    )
    attacker = generate_hybrid_keypair()
    attacker_vms = build_verification_methods(
        creds.agent_did,
        [
            (get_suite(attacker.classical.suite_id), attacker.classical.public_key),
            (get_suite(attacker.pq.suite_id), attacker.pq.public_key),
        ],
    )
    ok, msg = verify_package_signature(
        signed,
        storage_dir=target_dir,
        trust_policy=IdentityTrustPolicy.create(
            trusted_root_did=creds.agent_did,
            trusted_root_verification_methods=attacker_vms,
        ),
    )
    assert not ok
    assert "policy pin" in msg.lower()


def test_sign_mandate_refuses_keyless_parent():
    from kestrel_sovereign.spawn.mandate import SpawnMandate, sign_mandate

    mandate = SpawnMandate(
        parent_did="did:web:example.com:ghost", purpose="none",
        ttl_seconds=60, max_child_depth=1,
    )
    with pytest.raises(ValueError, match="neither a hybrid identity nor a legacy"):
        sign_mandate(mandate, None, parent_identity=None)


# ---------------------------------------------------------------------------
# Quickstart zero-config contract (CI clean-install regression)
# ---------------------------------------------------------------------------

def test_quickstart_defaults_domain_to_localhost(tmp_path, monkeypatch):
    """kestrel setup --quickstart on a clean box must not block on the
    did:web domain: it defaults to 'localhost' (recorded, persisted)
    rather than falling back to a classical identity."""
    from kestrel_sovereign.setup.steps.agent import _ensure_did_web_domain
    from kestrel_sovereign.setup.context import Flow, SetupContext

    monkeypatch.delenv(DID_WEB_DOMAIN_ENV, raising=False)
    monkeypatch.delenv(IDENTITY_METHOD_ENV, raising=False)

    ctx = SetupContext(
        project_dir=tmp_path,
        agent_data_root=tmp_path / "agent_data",
        flow=Flow.QUICKSTART,
        prompter=None,  # quickstart branch never prompts
    )
    assert _ensure_did_web_domain(ctx) is True
    assert os.environ.get(DID_WEB_DOMAIN_ENV) == "localhost"
    assert not ctx.blockers
    assert any("localhost" in r for r in ctx.changes)
    assert f"{DID_WEB_DOMAIN_ENV}=localhost" in (tmp_path / ".env").read_text()
