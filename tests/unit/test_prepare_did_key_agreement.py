import json
from http.server import BaseHTTPRequestHandler

import pytest

from kestrel_sovereign.identity.did_web import build_did, build_did_document, resolve
from kestrel_sovereign.identity.identity_package import AgentIdentityPackage
from kestrel_sovereign.identity.sealed_export import (
    SealedExportError,
    agent_kem_key_paths,
    load_agent_kem_keypair,
    open_identity_export,
    recipient_keys_from_did_document,
    seal_identity_package,
    with_agent_key_agreement,
)
from kestrel_sovereign.inception_service import generate_born_hybrid_identity, save_born_hybrid_identity
from scripts.prepare_did_key_agreement import prepare_key_agreement
from tests.utils.outbound_tls import route_outbound_tls_peer
from tests.utils.tls import make_tls_contexts, tls_http_server


@pytest.fixture
def existing_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("KESTREL_DATA_KEY", "test-master-key-for-encryption-32chars!")
    slug = "recipient"
    document, identity, archival = generate_born_hybrid_identity("example.com", slug)
    old_document = {key: value for key, value in document.items() if key != "keyAgreement"}
    save_born_hybrid_identity(old_document, identity, archival, slug, tmp_path)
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


def test_backfill_refuses_mismatched_public_identity_before_minting(existing_agent, tmp_path):
    old, _, slug = existing_agent
    other, _, _ = generate_born_hybrid_identity("example.com", slug)
    with pytest.raises(SealedExportError, match="public signing keys"):
        prepare_key_agreement({**old, "verificationMethod": other["verificationMethod"]}, tmp_path, slug)
    assert not any(path.exists() for path in agent_kem_key_paths(tmp_path, slug))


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
