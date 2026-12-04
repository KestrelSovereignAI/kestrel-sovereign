#!/usr/bin/env python3
"""
Live hybrid-rotation ceremony for Kestrel #1 (a.k.a. Emma).

This is the **real** version of the dry-run rehearsal at
``scripts/quantum_rotation_dry_run.py``. It runs against the
operator's actual ``agent_data/Emma/`` directory, the agent's
real legacy ECDSA keypair, and produces artifacts the operator
will publish to a real HTTPS domain.

Pre-flight requirements
-----------------------

1. ``KESTREL_DATA_KEY`` set in env — the master key used to
   encrypt private-key bundles at rest.
2. ``--did-domain`` reachable over HTTPS, with a static-file host
   ready to serve ``https://<domain>/<slug>/did.json``.
3. Pre-ceremony backup taken (use ``quantum_pre_ceremony_backup.py``)
   and verified at an off-disk location (Google Drive, etc.).
4. Operator has decided whether the agent process should be
   running during the ceremony. The ceremony itself only reads
   the legacy key from disk and writes new keys; it does not
   touch the live agent process. But after the cutoff, the agent
   should be restarted with the new hybrid keys.

What the ceremony does
----------------------

1. Loads Kestrel #1's legacy ECDSA private key from
   ``agent_data/Emma/`` via SecureKeyStorage.
2. Verifies the loaded key matches the public key recorded in
   the existing DID document JSON (sanity check — refuses to run
   if they don't match, since that means the wrong key is loaded).
3. Generates a fresh SLH-DSA-SHA2-128s archival keypair.
4. Calls ``rotation_ceremony.run_rotation_ceremony`` to mint:
   - A new hybrid Ed25519 + ML-DSA-65 keypair
   - A signed succession statement (legacy → hybrid)
   - The new ``did.json`` for the ``did:web`` identity
5. Self-verifies the result (built into ``run_rotation_ceremony``).
6. Persists the new private keys via SecureKeyStorage:
   - ``<slug>_ed25519`` (classical hybrid half)
   - ``<slug>_mldsa65`` (post-quantum hybrid half)
   - ``<slug>_archival_slhdsa`` (SLH-DSA archival)
7. Writes the new ``did.json`` and the signed succession statement
   to a staging output directory ready for the operator to commit
   to the agent-identities repo.
8. Does NOT publish anything, restart the agent, or destroy the
   legacy key. Those are explicitly operator-driven follow-ups.

Usage
-----

::

    export KESTREL_DATA_KEY='<existing master key>'
    uv run python scripts/quantum_kestrel_1_ceremony.py \\
        --did-domain agents.kestrelsovereign.com \\
        --did-slug   kestrel \\
        --effective-from 2026-05-05T17:00:00+00:00

Optionally::

    --agent-data-dir /path/to/agent_data/Emma  (default: agent_data/Emma)
    --legacy-eth-address 0xB4E7F05F...           (default: derived from existing DID JSON)
    --output-dir /tmp/kestrel-1-ceremony-<timestamp>  (default; auto-timestamped)
    --skip-confirm  (skip the interactive y/N gate; still requires explicit env var)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import (
    Encoding, PublicFormat,
)

from kestrel_sovereign.identity.did_web import build_verification_methods
from kestrel_sovereign.identity.rotation_ceremony import run_rotation_ceremony
from kestrel_sovereign.identity.sealed_export import (
    SealedExportError,
    agent_kem_key_paths,
    detect_agent_kem_slug,
)
from kestrel_sovereign.inception_service import save_born_hybrid_identity
from kestrel_sovereign.security.crypto_suite import (
    Keypair,
    Secp256k1Suite,
    SLHDSASHA2128sSuite,
)
from kestrel_sovereign.security.key_storage import SecureKeyStorage


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AGENT_DATA = PROJECT_ROOT / "agent_data" / "Emma"
GO_AHEAD_ENV = "KESTREL_CEREMONY_CONFIRM"


def _step(title: str) -> None:
    print(f"\n=== {title} ===")


def _ok(msg: str) -> None:
    print(f"  OK   {msg}")


def _info(msg: str) -> None:
    print(f"       {msg}")


def _err(msg: str) -> None:
    print(f"  ERR  {msg}", file=sys.stderr)


def _write_new_file(path: Path, payload: bytes, rollback: ExitStack) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    rollback.callback(path.unlink, missing_ok=True)
    with os.fdopen(descriptor, "wb") as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())


def _public_key_to_uncompressed_hex(public_key) -> str:
    raw = public_key.public_bytes(
        encoding=Encoding.X962,
        format=PublicFormat.UncompressedPoint,
    )
    return raw.hex()


def _load_existing_did_doc(agent_data: Path, eth_address: str) -> dict:
    did_doc_path = agent_data / f"kestrel_{eth_address}.json"
    if not did_doc_path.exists():
        raise SystemExit(
            f"error: DID document not found at {did_doc_path}. "
            f"Pass --legacy-eth-address explicitly if the address differs."
        )
    return json.loads(did_doc_path.read_text())


def _derive_eth_address_from_filenames(agent_data: Path) -> str:
    """Find the agent's Ethereum address by inspecting filenames in the
    data dir. Each Kestrel agent persists ``kestrel_<eth_address>.json``
    + ``kestrel_<eth_address>.key.enc`` siblings. If both exist with
    matching addresses, that's the agent's identity.
    """
    candidates = sorted(agent_data.glob("kestrel_0x*.json"))
    if not candidates:
        raise SystemExit(
            f"error: no kestrel_0x*.json file found in {agent_data}; "
            f"pass --legacy-eth-address explicitly."
        )
    if len(candidates) > 1:
        raise SystemExit(
            f"error: multiple kestrel_0x*.json files in {agent_data}; "
            f"pass --legacy-eth-address explicitly to disambiguate: "
            f"{[c.name for c in candidates]}"
        )
    return candidates[0].stem.removeprefix("kestrel_")


def _confirm_go_ahead() -> None:
    """Refuses to run unless the operator has explicitly set
    ``KESTREL_CEREMONY_CONFIRM=I-have-backups-and-want-to-rotate``.

    This is a deliberate footgun-removal: the ceremony writes new keys
    and mints a succession statement that, once distributed, cannot
    be retracted. Anyone running this script must be running it on
    purpose.
    """
    expected = "I-have-backups-and-want-to-rotate"
    actual = os.environ.get(GO_AHEAD_ENV, "")
    if actual != expected:
        _err(
            f"refusing to run without explicit confirmation. To proceed, set:\n"
            f"  export {GO_AHEAD_ENV}='{expected}'\n"
            f"and re-run. This is a one-time gate to prevent accidental "
            f"ceremony runs."
        )
        sys.exit(2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1] if __doc__ else None)
    parser.add_argument(
        "--did-domain", required=True,
        help="HTTPS-served domain for the new did:web identity, "
             "e.g. agents.kestrelsovereign.com",
    )
    parser.add_argument(
        "--did-slug", required=True,
        help="Path segment after the domain, e.g. 'kestrel'. The new "
             "DID will be did:web:<domain>:<slug>.",
    )
    parser.add_argument(
        "--effective-from", required=True,
        help="ISO 8601 UTC cutoff timestamp, e.g. "
             "2026-05-05T17:00:00+00:00. Must be in the future.",
    )
    parser.add_argument(
        "--agent-data-dir",
        type=Path,
        default=DEFAULT_AGENT_DATA,
        help=f"Path to Kestrel #1's agent data dir. Default: {DEFAULT_AGENT_DATA}",
    )
    parser.add_argument(
        "--legacy-eth-address",
        default=None,
        help="The agent's Ethereum address (0x-prefixed). Defaults to "
             "auto-detected from kestrel_0x*.json in the data dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write the new did.json + succession statement. "
             "Defaults to /tmp/kestrel-1-ceremony-<timestamp>/.",
    )
    parser.add_argument(
        "--reason",
        default="Quantum Hardening Wave 3 migration (epic #921)",
        help="Free-text reason recorded in the succession statement.",
    )
    args = parser.parse_args()

    print("Kestrel #1 / Emma — hybrid-rotation ceremony (LIVE)")
    print(f"Started:        {datetime.now(timezone.utc).isoformat()}")

    # Tighten umask BEFORE any file writes — including the
    # SecureKeyStorage.save_*() calls in step 4. Caught at runtime on
    # the first live ceremony: with the default 022 umask the
    # newly-written .key.enc / .bytes.enc files landed at 0644
    # (group/world readable) and had to be chmod-tightened after the
    # fact. Setting umask here makes every file the script touches
    # owner-only by default.
    os.umask(0o077)

    # Pre-flight: env vars and confirmation
    if "KESTREL_DATA_KEY" not in os.environ:
        _err("KESTREL_DATA_KEY is required to decrypt the legacy private key.")
        return 2
    _confirm_go_ahead()

    # Pre-flight: timestamp validity
    try:
        cutoff = datetime.fromisoformat(args.effective_from)
    except ValueError as e:
        _err(f"--effective-from is not a valid ISO 8601 timestamp: {e}")
        return 2
    if cutoff.tzinfo is None:
        _err("--effective-from must be timezone-aware (e.g. ...+00:00 or ...Z)")
        return 2
    now = datetime.now(timezone.utc)
    if cutoff <= now:
        _err(f"--effective-from {args.effective_from} is not in the future "
             f"(now is {now.isoformat()}). Pick a later timestamp.")
        return 2
    minutes_ahead = (cutoff - now).total_seconds() / 60
    _info(f"cutoff is {minutes_ahead:.1f} minutes from now")

    # Pre-flight: data dir + legacy address
    agent_data = args.agent_data_dir.resolve()
    if not agent_data.is_dir():
        _err(f"agent data dir does not exist: {agent_data}")
        return 2
    slug = args.did_slug
    try:
        kem_paths = agent_kem_key_paths(agent_data, slug)
        existing_kem_slug = detect_agent_kem_slug(agent_data)
    except SealedExportError as exc:
        _err(str(exc))
        return 2
    if existing_kem_slug is not None and existing_kem_slug != slug:
        existing_file = f"{existing_kem_slug}_x25519.key.enc"
        _err(f"existing key-agreement custody {existing_file!r} uses a different slug")
        return 2
    signing_paths = (
        agent_data / f"{slug}_ed25519.key.enc",
        agent_data / f"{slug}_mldsa65.bytes.enc",
        agent_data / f"{slug}_archival_slhdsa.bytes.enc",
        agent_data / f"{slug}_archival_slhdsa_pub.bytes.enc",
    )
    present = [path.name for path in (*signing_paths, *kem_paths) if os.path.lexists(path)]
    if present:
        _err(f"refusing to replace existing custody for {slug!r}: {', '.join(present)}")
        return 2
    if args.output_dir is None:
        ts = now.strftime("%Y%m%d-%H%M%SZ")
        args.output_dir = Path(f"/tmp/kestrel-1-ceremony-{ts}")
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.exists():
        _err(f"output dir {args.output_dir} already exists; refusing to clobber")
        return 1
    eth_address = args.legacy_eth_address or _derive_eth_address_from_filenames(agent_data)
    _info(f"agent data dir: {agent_data}")
    _info(f"legacy address: {eth_address}")

    legacy_did = f"did:pkh:eip155:1:{eth_address}"

    storage = SecureKeyStorage(storage_dir=agent_data)

    # ------------------------------------------------------------------
    # Step 1: load and verify legacy keypair
    # ------------------------------------------------------------------
    _step("Step 1: load legacy ECDSA keypair from SecureKeyStorage")
    try:
        legacy_priv = storage.load_private_key(f"kestrel_{eth_address}")
    except Exception as e:
        _err(f"could not load legacy private key: {e}")
        return 1
    legacy_pub = legacy_priv.public_key()
    if not isinstance(legacy_pub, ec.EllipticCurvePublicKey):
        _err(f"loaded key is not an ECDSA key: {type(legacy_pub).__name__}")
        return 1
    if not isinstance(legacy_pub.curve, ec.SECP256K1):
        _err(f"loaded key is not on SECP256K1: {legacy_pub.curve.name}")
        return 1
    pub_hex = _public_key_to_uncompressed_hex(legacy_pub)
    _ok(f"loaded legacy ECDSA key (uncompressed pub: {pub_hex[:24]}...)")

    # Cross-check: existing DID document records this same key
    did_doc = _load_existing_did_doc(agent_data, eth_address)
    recorded_pub_hex = (
        did_doc.get("publicKey", [{}])[0].get("publicKeyHex")
        or did_doc.get("verificationMethod", [{}])[0].get("publicKeyHex")
    )
    if not recorded_pub_hex:
        _err("existing DID document has no publicKeyHex to cross-check")
        return 1
    if recorded_pub_hex.lower() != pub_hex.lower():
        _err(
            "loaded private key's public side does NOT match the public key "
            "in the existing DID document. The wrong key was loaded; refusing "
            "to sign a succession statement."
        )
        return 1
    _ok("loaded key cross-checked against existing DID document — match")

    secp = Secp256k1Suite()
    legacy_kp = Keypair(
        suite_id=secp.alg_id,
        private_key=legacy_priv,
        public_key=legacy_pub,
    )
    legacy_vms = build_verification_methods(legacy_did, [(secp, legacy_pub)])
    legacy_kid = legacy_vms[0]["id"].rsplit("#", 1)[-1]

    # ------------------------------------------------------------------
    # Step 2: SLH-DSA archival keypair
    # ------------------------------------------------------------------
    _step("Step 2: mint SLH-DSA-SHA2-128s archival keypair")
    slh = SLHDSASHA2128sSuite()
    archival_kp = slh.generate_keypair()
    _ok("archival keypair generated (FIPS 205, hash-based)")
    _info(f"public {len(archival_kp.public_key)} bytes, "
          f"private {len(archival_kp.private_key)} bytes")

    # ------------------------------------------------------------------
    # Step 3: run the ceremony
    # ------------------------------------------------------------------
    _step("Step 3: run rotation_ceremony.run_rotation_ceremony")
    result = run_rotation_ceremony(
        predecessor_did=legacy_did,
        predecessor_keypair=legacy_kp,
        predecessor_kid=legacy_kid,
        predecessor_verification_methods=legacy_vms,
        new_did_domain=args.did_domain,
        new_did_slug=args.did_slug,
        reason=args.reason,
        effective_from=args.effective_from,
        archival_keypair=archival_kp,
    )
    new_did = result.new_identity.did
    _ok(f"new DID: {new_did}")
    _ok("ceremony self-verified before returning")

    did_doc_path = args.output_dir / "did.json"
    succession_path = args.output_dir / "succession-statement.json"
    agent_succession_dir = agent_data / "successions"
    agent_succession_path = agent_succession_dir / f"{slug}.json"
    succession_payload = json.dumps(result.succession_statement.to_dict(), indent=2, sort_keys=True).encode("utf-8")
    publishable_document = dict(result.new_identity.did_document)

    _step("Step 4: persist new keys via SecureKeyStorage")
    with ExitStack() as rollback:
        # Stage encrypted keys before touching active custody. Every final path
        # is created exclusively, so an interrupted write can remove its own files.
        with tempfile.TemporaryDirectory(prefix=".rotation-stage-", dir=agent_data) as stage:
            staging_dir = Path(stage)
            staged_paths = save_born_hybrid_identity(
                publishable_document, result.new_identity, archival_kp, slug, staging_dir,
            )
            staged_did = staging_dir / f"{slug}_did.json"
            for source in staged_paths:
                if source != staged_did:
                    _write_new_file(agent_data / source.name, source.read_bytes(), rollback)

        _step("Step 5: write artifacts to output directory")
        args.output_dir.mkdir(parents=True, mode=0o700)
        rollback.callback(args.output_dir.rmdir)
        did_payload = json.dumps(publishable_document, indent=2, sort_keys=True).encode("utf-8")
        _write_new_file(did_doc_path, did_payload, rollback)
        _write_new_file(succession_path, succession_payload, rollback)

        # Keep the chain available to the agent at startup and preserve existing archives.
        try:
            agent_succession_dir.mkdir(mode=0o700)
        except FileExistsError:
            if not agent_succession_dir.is_dir():
                raise
        else:
            rollback.callback(agent_succession_dir.rmdir)
        agent_succession_dir.chmod(0o700)
        _write_new_file(agent_succession_path, succession_payload, rollback)
        rollback.pop_all()

    _ok(f"did.json -> {did_doc_path} ({len(did_payload)} bytes)")
    _ok(f"succession-statement.json -> {succession_path} ({len(succession_payload)} bytes)")
    _ok(f"agent-side archive -> {agent_succession_path}")

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Ceremony complete.")
    print("=" * 60)
    print()
    print(f"  Legacy DID:     {legacy_did}")
    print(f"  New DID:        {new_did}")
    print(f"  Cutoff:         {args.effective_from}  ({minutes_ahead:.0f} min from now)")
    print()
    print("Operator next steps (DO THESE BEFORE THE CUTOFF):")
    print(f"  1. Commit {did_doc_path.name} to KestrelSovereignAI/agent-identities")
    print(f"     at path {args.did_slug}/did.json:")
    print(f"       cd /path/to/agent-identities clone")
    print(f"       mkdir -p {args.did_slug}")
    print(f"       cp {did_doc_path} {args.did_slug}/did.json")
    print(f"       git add {args.did_slug}/did.json")
    print(f'       git commit -m "publish initial did.json for {new_did}"')
    print(f"       git push origin main")
    print(f"  2. Verify HTTPS resolution:")
    print(f"       curl -sI https://{args.did_domain}/{args.did_slug}/did.json")
    print(f"  3. Stop Emma if running, point her at the new keys, restart.")
    print()
    print("DO NOT destroy the legacy private key yet. Wait for a 7-day")
    print("rollback window with the new identity producing artifacts that")
    print("verify under the chain walker before secure-deleting it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
