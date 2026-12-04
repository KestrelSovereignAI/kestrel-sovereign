import json
import os
import sys
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace

import pytest

from kestrel_sovereign.identity.did_web import build_did, build_did_document, resolve
from kestrel_sovereign.identity.identity_package import AgentIdentityPackage
from kestrel_sovereign.identity.sealed_export import (
    SealedExportError,
    agent_kem_key_paths,
    load_agent_kem_keypair,
    open_identity_export,
    recipient_keys_from_did_document,
    save_agent_kem_keypair,
    seal_identity_package,
    with_agent_key_agreement,
)
from kestrel_sovereign.inception_service import generate_born_hybrid_identity, save_born_hybrid_identity
from kestrel_sovereign.identity.runtime_identity import load_agent_identity
from kestrel_sovereign.identity.succession import verify_succession
from scripts.prepare_did_key_agreement import prepare_key_agreement
from tests.utils.outbound_tls import route_outbound_tls_peer
from tests.utils.tls import make_tls_contexts, tls_http_server


@pytest.fixture
def existing_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("KESTREL_DATA_KEY", "test-master-key-for-encryption-32chars!")
    slug = "recipient"
    document, identity, archival = generate_born_hybrid_identity("example.com", slug)
    save_born_hybrid_identity(document, identity, archival, slug, tmp_path)
    old_document = {key: value for key, value in document.items() if key != "keyAgreement"}
    (tmp_path / f"{slug}_did.json").write_text(json.dumps(old_document), encoding="utf-8")
    for path in agent_kem_key_paths(tmp_path, slug):
        path.unlink()
    return old_document, identity, slug


def test_backfill_preserves_signing_material_and_reuses_kem(existing_agent, tmp_path):
    old, identity, slug = existing_agent
    assert "key_agreement_keypair" not in repr(identity)
    signing_paths = sorted(tmp_path.glob("*.enc"))
    signing_material = {path: path.read_bytes() for path in signing_paths}

    updated = prepare_key_agreement(old, tmp_path, slug)
    kem_material = {path: path.read_bytes() for path in agent_kem_key_paths(tmp_path, slug)}
    assert prepare_key_agreement(old, tmp_path, slug) == updated
    assert prepare_key_agreement(updated, tmp_path, slug) == updated
    assert {key: updated[key] for key in old} == old
    assert {path: path.read_bytes() for path in signing_material} == signing_material
    assert {path: path.read_bytes() for path in kem_material} == kem_material
    assert {method["id"].split("#")[-1] for method in updated["keyAgreement"]} == {
        "kem-x25519", "kem-mlkem768",
    }


def test_backfill_retries_a_partial_review_file_with_the_same_keys(existing_agent, tmp_path, monkeypatch):
    from scripts.prepare_did_key_agreement import main

    _, _, slug = existing_agent
    input_did = tmp_path / f"{slug}_did.json"
    output = tmp_path / "review.json"
    monkeypatch.setattr(sys, "argv", [
        "prepare_did_key_agreement.py", "--agent-data-dir", str(tmp_path), "--slug", slug,
        "--did-document", str(input_did), "--output", str(output),
    ])
    original_open = Path.open

    def fail_review_write(path, mode="r", *args, **kwargs):
        handle = original_open(path, mode, *args, **kwargs)
        if path != output or mode != "x":
            return handle

        def write_prefix(payload):
            handle.write(payload[:12])
            raise OSError("injected review write failure")

        @contextmanager
        def partial_output():
            with handle:
                yield SimpleNamespace(write=write_prefix)

        return partial_output()

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", fail_review_write)
        with pytest.raises(SystemExit) as raised:
            main()
    assert raised.value.code == 1
    assert not output.exists()
    stored = {path: path.read_bytes() for path in agent_kem_key_paths(tmp_path, slug)}

    main()
    assert "keyAgreement" in json.loads(output.read_text())
    assert {path: path.read_bytes() for path in stored} == stored


def test_backfill_refuses_mismatched_public_identity_before_minting(existing_agent, tmp_path):
    old, _, slug = existing_agent
    other, _, _ = generate_born_hybrid_identity("example.com", slug)
    with pytest.raises(SealedExportError, match="public signing keys"):
        prepare_key_agreement({**old, "verificationMethod": other["verificationMethod"]}, tmp_path, slug)
    assert not any(path.exists() for path in agent_kem_key_paths(tmp_path, slug))


def test_backfill_refuses_conflicting_published_key_agreement(existing_agent, tmp_path):
    old, identity, slug = existing_agent
    updated = prepare_key_agreement(old, tmp_path, slug)
    unrelated = with_agent_key_agreement(old, identity.key_agreement_keypair)

    with pytest.raises(SealedExportError, match="differ from local KEM custody"):
        prepare_key_agreement(unrelated, tmp_path, slug)

    assert prepare_key_agreement(updated, tmp_path, slug) == updated


def test_backfill_refuses_a_reserved_method_collision_before_storing_keys(existing_agent, tmp_path):
    old, identity, slug = existing_agent
    method = with_agent_key_agreement(old, identity.key_agreement_keypair)["keyAgreement"][0]
    conflicting = {**old, "verificationMethod": [*old["verificationMethod"], method]}

    with pytest.raises(SealedExportError, match="already used"):
        prepare_key_agreement(conflicting, tmp_path, slug)

    assert not any(path.exists() for path in agent_kem_key_paths(tmp_path, slug))


def test_backfill_of_rotated_identity_preserves_succession_after_publication(post_ceremony_material):
    state = post_ceremony_material
    identity = load_agent_identity(state.legacy_key_id, storage_dir=state.storage_dir)
    original = {
        "id": identity.signing_did,
        "verificationMethod": identity.new_verification_methods,
        "alsoKnownAs": [state.legacy_did],
    }

    updated = prepare_key_agreement(original, state.storage_dir, state.slug, legacy_key_id=state.legacy_key_id)

    assert updated["verificationMethod"] == original["verificationMethod"]
    assert recipient_keys_from_did_document(updated).pq_alg == "ml-kem-768"
    verdict = verify_succession(identity.succession_statement, did_web_resolver=lambda _did: updated)
    assert verdict.ok, verdict.reason


def test_backfill_refuses_to_add_a_second_kem_slug(existing_agent, tmp_path):
    old, identity, slug = existing_agent
    save_agent_kem_keypair(identity.key_agreement_keypair, "different", tmp_path)

    with pytest.raises(SealedExportError, match="distinct slug"):
        prepare_key_agreement(old, tmp_path, slug)

    assert not any(path.exists() for path in agent_kem_key_paths(tmp_path, slug))


def test_kem_install_rolls_back_completed_files_on_a_write_failure(existing_agent, tmp_path, monkeypatch):
    _, identity, slug = existing_agent
    original_open = os.open

    def fail_second_open(file, flags, mode=0o777, *, dir_fd=None):
        if Path(file) == tmp_path / f"{slug}_mlkem768.bytes.enc" and flags & os.O_EXCL:
            raise OSError("simulated exclusive write failure")
        return original_open(file, flags, mode, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", fail_second_open)
        with pytest.raises(OSError, match="simulated exclusive write failure"):
            save_agent_kem_keypair(identity.key_agreement_keypair, slug, tmp_path)

    assert not any(path.exists() for path in agent_kem_key_paths(tmp_path, slug))
    assert save_agent_kem_keypair(identity.key_agreement_keypair, slug, tmp_path) == agent_kem_key_paths(tmp_path, slug)


def test_sender_resolves_keys_over_verified_https_and_recipient_unseals(existing_agent, tmp_path, monkeypatch):
    original, identity, slug = existing_agent
    prepare_key_agreement(original, tmp_path, slug)
    recipient_pair = load_agent_kem_keypair(slug, tmp_path)
    hostname = "kem-recipient.example"
    tls, _, cert = make_tls_contexts(tmp_path, hostname, ip_addresses=())
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    payload = b""

    class PublicDidHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == f"/{slug}/did.json"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with tls_http_server(tls, PublicDidHandler) as server:
        did = build_did(hostname, [slug], port=server.server_port)
        public_document = build_did_document(did, identity.keypair.public_keys())
        payload = json.dumps(with_agent_key_agreement(public_document, recipient_pair)).encode()
        route_outbound_tls_peer(monkeypatch, hostname=hostname, target_port=server.server_port, dns_validations=1)
        recipient = recipient_keys_from_did_document(resolve(did))

    package = AgentIdentityPackage(
        did="did:web:sender.example:agent", agent_name="Sender", created_at="2026-12-04T17:00:00Z",
        constitution_hash="test-hash", constitution_text="Synthetic payload",
    )
    capsule = seal_identity_package(package, recipient)
    assert open_identity_export(capsule, storage_dir=tmp_path).to_json() == package.to_json()
    _, other, _ = generate_born_hybrid_identity("example.com", "other")
    with pytest.raises(SealedExportError):
        open_identity_export(capsule, kem_keypair=other.key_agreement_keypair)
