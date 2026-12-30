"""The signature policy comes from the keys the verifier trusts.

An artifact must not pick its own policy. If a legacy-only signature were
judged by the artifact's shape, anyone holding a pre-rotation classical key
could leave out the hybrid ``signatures`` and be checked against the
classical half alone. These tests pin the one rule,
:func:`policy_for_trusted_methods`, and every verifier that now applies it.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from kestrel_sovereign.constitution.amendment_artifact import (
    AmendmentArtifactError,
    build_hybrid_signed_reanchor_artifact,
    build_legacy_signed_reanchor_artifact,
    did_document_from_legacy_public_key,
    verify_reanchor_artifact,
)
from kestrel_sovereign.constitution.grants import (
    GrantResolution,
    build_grant_baseline,
)
from kestrel_sovereign.constitution.source_descriptor import (
    SOURCE_KIND_PACKAGE,
    ConstitutionSourceError,
    build_hybrid_signed_source_descriptor,
    build_legacy_signed_source_descriptor,
    verify_source_descriptor,
)
from kestrel_sovereign.constitution.workspace_disposition import (
    build_legacy_signed_workspace_disposition,
    verify_workspace_disposition,
    workspace_path_policy_evidence,
)
from kestrel_sovereign.features.computer_use.policy import (
    load_computer_use_config,
)
from kestrel_sovereign.identity.did_web import build_verification_methods
from kestrel_sovereign.identity.inception_did_web import create_did_web_identity
from kestrel_sovereign.identity.sealed_export import agent_kem_public_multibases
from kestrel_sovereign.identity.succession import _adaptive_predecessor_policy
from kestrel_sovereign.knowledge.corpus_exclusions import (
    CorpusExclusionManifestError,
    build_hybrid_signed_corpus_exclusions,
    build_legacy_signed_corpus_exclusions,
    verify_corpus_exclusions,
)
from kestrel_sovereign.security.crypto_suite import (
    Ed25519Suite,
    MLDSA65Suite,
    Secp256k1Suite,
)
from kestrel_sovereign.security.hybrid_kem import generate_hybrid_kem_keypair
from kestrel_sovereign.security.signature_verification import (
    policy_for_trusted_methods,
)
from kestrel_sovereign.security.verify_policy import VerifyPolicy


DID = "did:web:sovereign.example:policy"


def _vm(suite, kid: str) -> dict:
    return build_verification_methods(
        DID, [(suite, suite.generate_keypair().public_key)], kid_prefix=kid
    )[0]


def _kem_vms() -> list[dict]:
    classical, pq = agent_kem_public_multibases(generate_hybrid_kem_keypair())
    return [
        {"id": f"{DID}#kem-x25519", "type": "Multikey", "controller": DID,
         "publicKeyMultibase": classical},
        {"id": f"{DID}#kem-mlkem768", "type": "Multikey", "controller": DID,
         "publicKeyMultibase": pq},
    ]


_LEGACY_HEX_VM = {
    "id": f"{DID}#keys-1",
    "type": "EcdsaSecp256k1VerificationKey2019",
    "controller": DID,
    "publicKeyHex": "04" + "00" * 64,
}


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("methods", "expected"),
    [
        pytest.param([], VerifyPolicy.LEGACY_ALLOWED, id="empty"),
        pytest.param(
            [_LEGACY_HEX_VM], VerifyPolicy.LEGACY_ALLOWED, id="legacy-hex-only"
        ),
        pytest.param(
            lambda: [_vm(Secp256k1Suite(), "k"), _vm(Ed25519Suite(), "e")],
            VerifyPolicy.LEGACY_ALLOWED,
            id="classical-multikeys",
        ),
        pytest.param(
            lambda: [_vm(Ed25519Suite(), "e"), *_kem_vms()],
            VerifyPolicy.LEGACY_ALLOWED,
            id="classical-plus-kem",
        ),
        pytest.param(
            lambda: [_vm(Ed25519Suite(), "e"), _vm(MLDSA65Suite(), "m")],
            VerifyPolicy.HYBRID_REQUIRED,
            id="post-quantum-signing-key",
        ),
        pytest.param(
            lambda: [_LEGACY_HEX_VM, _vm(MLDSA65Suite(), "m")],
            VerifyPolicy.HYBRID_REQUIRED,
            id="post-quantum-beside-legacy-hex",
        ),
        pytest.param(
            [{"id": f"{DID}#x", "publicKeyMultibase": "zNotAKey"}],
            VerifyPolicy.HYBRID_REQUIRED,
            id="undecodable-multibase",
        ),
        pytest.param(
            [{"id": f"{DID}#x", "publicKeyMultibase": 7}],
            VerifyPolicy.HYBRID_REQUIRED,
            id="non-string-multibase",
        ),
        pytest.param(
            ["not-an-object"], VerifyPolicy.HYBRID_REQUIRED, id="non-object-entry"
        ),
        pytest.param(
            {"id": "not-a-list"}, VerifyPolicy.HYBRID_REQUIRED, id="not-a-list"
        ),
        pytest.param(None, VerifyPolicy.HYBRID_REQUIRED, id="none"),
    ],
)
def test_the_policy_follows_the_trusted_keys(methods, expected):
    if callable(methods):
        methods = methods()
    assert policy_for_trusted_methods(methods) is expected


def test_succession_takes_its_predecessor_policy_from_the_shared_rule():
    """Succession used to skip a method it could not decode, so an
    unreadable key left a classical predecessor signature enough. It now
    asks the shared rule, which fails closed."""
    unreadable = [
        _vm(Ed25519Suite(), "e"),
        {"id": f"{DID}#x", "type": "Multikey", "publicKeyMultibase": "zNotAKey"},
    ]
    assert (
        _adaptive_predecessor_policy(DID, unreadable)
        is VerifyPolicy.HYBRID_REQUIRED
    )
    assert (
        _adaptive_predecessor_policy(DID, [_vm(Ed25519Suite(), "e")])
        is VerifyPolicy.LEGACY_ALLOWED
    )


# ---------------------------------------------------------------------------
# The four Sovereign-signed artifact families
# ---------------------------------------------------------------------------
#
# A trust root that moved to hybrid keys but still lists its old classical
# ``publicKey``. Before the fix, an artifact signed by that classical key
# alone verified against it.

TEXT = b"# Governing constitution\n"
TEXT_SHA = hashlib.sha256(TEXT).hexdigest()
TARGET_DID = "did:web:agents.example:target"
MERIDIAN = "did:web:agents.example:meridian"
SESSION = "dcd6f767-829d-4a7d-b8c7-d7a722e5de13"


@pytest.fixture(scope="module")
def roots():
    hybrid = create_did_web_identity("sovereign.example", "root")
    legacy = Secp256k1Suite().generate_keypair()
    legacy_only = did_document_from_legacy_public_key(hybrid.did, legacy.public_key)
    rotated = {**hybrid.did_document, "publicKey": legacy_only["publicKey"]}
    assert policy_for_trusted_methods(rotated["verificationMethod"]) is (
        VerifyPolicy.HYBRID_REQUIRED
    )
    return {
        "did": hybrid.did,
        "hybrid_keypair": hybrid.keypair,
        "legacy_private_key": legacy.private_key,
        "rotated": rotated,
        "legacy_only": legacy_only,
    }


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "kestrel.toml").write_text(
        "[features.computer_use]\nenabled = true\n"
        f'allowed_paths = [{json.dumps(str(tmp_path / "allow"))}]\n'
    )
    baseline = build_grant_baseline(
        TARGET_DID,
        GrantResolution(
            frozenset({"filesystem_read", "filesystem_write"}),
            "legacy", "unavailable", "absent",
        ),
    )
    evidence = workspace_path_policy_evidence(
        load_computer_use_config(tmp_path / "kestrel_prime.db")
    )
    return baseline, evidence


def _check_reanchor(roots, document, *, hybrid):
    if hybrid:
        artifact = build_hybrid_signed_reanchor_artifact(
            signer_did=roots["did"], constitution_sha256=TEXT_SHA,
            keypair=roots["hybrid_keypair"],
        )
    else:
        artifact = build_legacy_signed_reanchor_artifact(
            signer_did=roots["did"], constitution_sha256=TEXT_SHA,
            private_key=roots["legacy_private_key"],
        )
    result = verify_reanchor_artifact(
        artifact, trusted_did_document=document,
        expected_constitution_sha256=TEXT_SHA,
    )
    if not result.ok:
        raise AmendmentArtifactError(result.reason)


def _check_source_descriptor(roots, document, *, hybrid):
    common = dict(
        signer_did=roots["did"], source_kind=SOURCE_KIND_PACKAGE,
        content_sha256=TEXT_SHA,
    )
    descriptor = (
        build_hybrid_signed_source_descriptor(
            **common, keypair=roots["hybrid_keypair"]
        )
        if hybrid
        else build_legacy_signed_source_descriptor(
            **common, private_key=roots["legacy_private_key"]
        )
    )
    verify_source_descriptor(descriptor, trusted_did_document=document)


def _check_corpus_exclusions(roots, document, *, hybrid):
    common = dict(
        signer_did=roots["did"], sequence=1,
        agents={MERIDIAN: {"session": [SESSION]}},
    )
    manifest = (
        build_hybrid_signed_corpus_exclusions(
            **common, keypair=roots["hybrid_keypair"]
        )
        if hybrid
        else build_legacy_signed_corpus_exclusions(
            **common, private_key=roots["legacy_private_key"]
        )
    )
    verify_corpus_exclusions(manifest, trusted_did_document=document)


def _workspace_proof(roots, workspace):
    baseline, evidence = workspace
    return build_legacy_signed_workspace_disposition(
        signer_did=roots["did"], private_key=roots["legacy_private_key"],
        target_did=TARGET_DID, prior_sha256="1" * 64,
        constitution_sha256=TEXT_SHA, grant_baseline=baseline,
        path_policy=evidence,
    )


def _verify_workspace(proof, document, workspace):
    baseline, _evidence = workspace
    verify_workspace_disposition(
        proof, trusted_did_document=document, target_did=TARGET_DID,
        constitution_sha256=TEXT_SHA, grant_baseline=baseline,
    )


_FAMILIES = {
    "reanchor": (_check_reanchor, AmendmentArtifactError),
    "source-descriptor": (_check_source_descriptor, ConstitutionSourceError),
    "corpus-exclusions": (_check_corpus_exclusions, CorpusExclusionManifestError),
}


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_a_hybrid_trust_root_refuses_a_legacy_only_artifact(roots, family):
    check, error = _FAMILIES[family]
    with pytest.raises(error, match="legacy-only signature is refused"):
        check(roots, roots["rotated"], hybrid=False)


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_a_legacy_trust_root_still_accepts_a_legacy_artifact(roots, family):
    check, _error = _FAMILIES[family]
    check(roots, roots["legacy_only"], hybrid=False)


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_a_hybrid_trust_root_accepts_a_hybrid_artifact(roots, family):
    check, _error = _FAMILIES[family]
    check(roots, roots["rotated"], hybrid=True)


def test_a_hybrid_trust_root_refuses_a_legacy_only_workspace_disposition(
    roots, workspace
):
    proof = _workspace_proof(roots, workspace)
    with pytest.raises(
        AmendmentArtifactError, match="legacy-only signature is refused"
    ):
        _verify_workspace(proof, roots["rotated"], workspace)


def test_a_legacy_trust_root_still_accepts_a_legacy_workspace_disposition(
    roots, workspace
):
    _verify_workspace(_workspace_proof(roots, workspace), roots["legacy_only"], workspace)


def test_an_unreadable_trust_root_key_refuses_a_legacy_only_artifact(roots):
    """A method the verifier cannot read might be a post-quantum key, so
    the legacy path stays closed."""
    unreadable = {
        **roots["legacy_only"],
        "verificationMethod": [
            {"id": f"{roots['did']}#x", "type": "Multikey",
             "publicKeyMultibase": "zNotAKey"},
        ],
    }
    with pytest.raises(
        AmendmentArtifactError, match="legacy-only signature is refused"
    ):
        _check_reanchor(roots, unreadable, hybrid=False)
