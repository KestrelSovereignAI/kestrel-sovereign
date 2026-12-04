#!/usr/bin/env python3
"""Prepare a public did:web update using an existing agent's local key custody."""

import argparse
import hmac
import json
from pathlib import Path

from kestrel_sovereign.identity.did_web import DidWebError, parse_signing_verification_methods
from kestrel_sovereign.inception_service import validate_did_web_slug
from kestrel_sovereign.identity.runtime_identity import RuntimeIdentityError, load_agent_identity
from kestrel_sovereign.identity.sealed_export import (
    SealedExportError,
    detect_agent_kem_slug,
    has_agent_kem_keypair,
    load_agent_kem_keypair,
    recipient_keys_from_did_document,
    save_agent_kem_keypair,
    with_agent_key_agreement,
)
from kestrel_sovereign.security.hybrid_kem import (
    decapsulate_hybrid, encapsulate_hybrid, generate_hybrid_kem_keypair,
)
from kestrel_sovereign.security.kem_suite import KEMSuiteError
from kestrel_sovereign.security.key_storage import KeyDecryptionError, MasterKeyNotConfiguredError


def prepare_key_agreement(
    document: dict, agent_data: Path, slug: str, *, legacy_key_id: str | None = None,
) -> dict:
    """Prove custody of the published identity before preparing its KEM update."""
    validate_did_web_slug(slug)
    identity = load_agent_identity(legacy_key_id=legacy_key_id, storage_dir=agent_data)
    if identity.hybrid_keypair is None or document.get("id") != identity.signing_did:
        raise SealedExportError("The document DID does not match the local hybrid identity")
    if not (agent_data / f"{slug}_ed25519.key.enc").is_file():
        raise SealedExportError("The KEM slug must match the local hybrid signing key files")

    local_ids = identity.signing_key_ids()
    local_keys = {suite.alg_id: suite.serialize_public_key(key)
                  for suite, key in identity.hybrid_keypair.public_keys()}
    published_keys = {}
    for method, suite, public_key in parse_signing_verification_methods(document):
        if suite.alg_id in local_keys:
            if (suite.alg_id in published_keys or method["id"] != local_ids[suite.alg_id]
                    or method.get("controller") != identity.signing_did):
                raise SealedExportError("The public signing methods do not match local custody")
            published_keys[suite.alg_id] = suite.serialize_public_key(public_key)
    if published_keys != local_keys:
        raise SealedExportError("The public signing keys do not match local custody")

    existing_slug = detect_agent_kem_slug(agent_data)
    if existing_slug is not None and existing_slug != slug:
        raise SealedExportError(f"KEM custody already uses the distinct slug {existing_slug!r}")

    existing_pair = has_agent_kem_keypair(slug, agent_data) or "keyAgreement" in document
    if existing_pair:
        keypair = load_agent_kem_keypair(slug, agent_data)
    else:
        keypair = generate_hybrid_kem_keypair()

    updated = with_agent_key_agreement(document, keypair)
    recipient = recipient_keys_from_did_document(updated)
    capsule, secret = encapsulate_hybrid(recipient.classical_public_key, recipient.pq_public_key)
    received = decapsulate_hybrid(capsule, keypair.classical, keypair.pq)
    if not hmac.compare_digest(secret, received):
        raise SealedExportError("The public keyAgreement methods do not match both private keys")
    if not existing_pair:
        save_agent_kem_keypair(keypair, slug, agent_data)
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-data-dir", type=Path, required=True)
    parser.add_argument("--slug", required=True, help="Local hybrid key filename prefix")
    parser.add_argument("--legacy-key-id", help="Predecessor key ID for a rotated identity")
    parser.add_argument("--did-document", type=Path, required=True, help="Current public DID JSON")
    parser.add_argument("--output", type=Path, required=True, help="Separate public JSON file for review")
    args = parser.parse_args()

    try:
        if args.output.resolve() == args.did_document.resolve():
            raise ValueError("Use a separate output file to review the publication change")
        agent_data = args.agent_data_dir.resolve(strict=True)
        if not agent_data.is_dir():
            raise ValueError("Agent data must be an existing directory")
        document = json.loads(args.did_document.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("The DID document must be a JSON object")
        updated = prepare_key_agreement(document, agent_data, args.slug, legacy_key_id=args.legacy_key_id)
        payload = json.dumps(updated, indent=2, ensure_ascii=False) + "\n"
        try:
            out = args.output.open("x", encoding="utf-8")
        except FileExistsError:
            if args.output.read_text(encoding="utf-8") != payload:
                raise ValueError("The existing output differs from the verified DID document. Use a new output file.") from None
        else:
            try:
                with out as review_file:
                    review_file.write(payload)
            except BaseException:
                args.output.unlink(missing_ok=True)
                raise
    except (DidWebError, RuntimeIdentityError, SealedExportError, KEMSuiteError,
            KeyDecryptionError, MasterKeyNotConfiguredError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
