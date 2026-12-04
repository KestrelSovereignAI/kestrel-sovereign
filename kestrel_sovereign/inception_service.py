#!/usr/bin/env python3
"""
Inception Service: A library for programmatically creating new Kestrel agents.

.. note::
   This module must **not** call ``load_dotenv()`` at import time. Doing so
   loaded the *current-directory* ``.env`` (e.g. a source checkout's key) into
   ``os.environ`` the moment the module was imported — even transitively, long
   before any target home was chosen. When setup then generated a *different*
   ``KESTREL_DATA_KEY`` for an explicit ``KESTREL_HOME`` target, inception
   encrypted the born identity with the stale current-directory key while the
   target ``.env`` persisted the freshly-generated one, so an immediate restart
   could not decrypt the identity (issue #2468). Dotenv loading must be
   *target-aware* and is the caller's responsibility. The setup ``keys`` step
   resolves the effective ``KESTREL_DATA_KEY`` deliberately; the CLI
   ``create`` / ``setup agent`` paths resolve it the same way before inception
   (``_apply_target_data_key_custody`` in ``cli.py``), loading the resolved
   project home's ``.env`` and refusing an exported⇄persisted key conflict.
"""

import logging
import json
from pathlib import Path
from dataclasses import dataclass
from contextlib import asynccontextmanager, AsyncExitStack, ExitStack
from cryptography.hazmat.primitives.asymmetric import ec
from kestrel_sovereign.storage import GraphNode
from kestrel_sovereign.storage.async_database import AsyncDatabase, DatabaseInitializationCleanupError, _close_owned_database
from kestrel_sovereign.storage.async_file_store import AsyncFileStore
from kestrel_sovereign.storage.async_graph_store import AsyncGraphStore
from kestrel_sovereign.execution_custody import (
    _host_identity_anchor_access, current_execution_custody,
    _explicit_control_chain, execution_terminal_error, is_execution_control_error,
)
from kestrel_sovereign.security.key_storage import secure_delete
import argparse
import sys
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from kestrel_sovereign.spawn.mandate import SpawnMandate
    from kestrel_sovereign.constitution.emancipation import EmancipationContract
    from kestrel_sovereign.constitution.genesis_audit import GenesisAuditor
from datetime import datetime, timezone
from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, PublicFormat, NoEncryption
import asyncio
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class AgentCredentials:
    agent_did: str
    db_path: str
    agent_name: str
    backup_prompt: str
    is_test_instance: bool = False
    test_cycle_id: Optional[str] = None
    openrouter_key_hash: Optional[str] = None  # For LLM billing/usage tracking
    is_demo: bool = False  # #766: agent is demo-scoped — destructive ops on it are safe

    # Allow this object to be awaited in async tests while remaining usable in sync code
    def __await__(self):
        async def _return_self():
            return self
        return _return_self().__await__()


@dataclass
class InceptionProviderRetirementOwner:
    """Retain exact unpublished native resources and their replacement-birth lock.

    Database-only acquisition and auxiliary retirement use the same owner as
    provider retirement; a provider is optional, not a prerequisite for custody.
    """
    provider_owner: object | None
    database: Optional[AsyncDatabase]
    directory_custody: Optional[ExitStack] = None
    auxiliary_databases: tuple[AsyncDatabase, ...] = ()

    def retain_database(self, database: AsyncDatabase) -> None:
        if self.database is None:
            self.database = database
        elif database is not self.database and all(database is not item for item in self.auxiliary_databases):
            self.auxiliary_databases += (database,)

    def provider_retirement_pending(self) -> bool:
        if self.provider_owner is None:
            return False
        provider = self.provider_owner.provider
        pending = getattr(type(provider), "has_pending_close_owners", None)
        return not callable(pending) or pending(provider)

    async def retire(self) -> None:
        failure = None
        if self.provider_owner is not None:
            try:
                await self.provider_owner.retire(join_native=True)
            except BaseException as error:
                failure = error
                if self.provider_retirement_pending():
                    error.inception_retirement_owner = self
                    raise
        # A native transport still borrowing this database must retire first.
        # Caller-supplied databases are never registered here.
        databases = tuple(db for db in (self.database, *self.auxiliary_databases) if db is not None)
        retained = []
        for database in databases:
            try:
                await _close_owned_database(database, failure)
            except BaseException as error:
                retained.append(database)
                failure = execution_terminal_error(
                    failure, error, retain_originals=True, isolate_control_originals=True,
                )
        self.database = retained[0] if retained else None
        self.auxiliary_databases = tuple(retained[1:])
        if retained:
            failure.inception_retirement_owner = self
            raise failure
        if self.directory_custody is not None:
            self.directory_custody.close()
            self.directory_custody = None
        if failure is not None:
            raise failure


def generate_secp256k1_keypair() -> tuple[ec.EllipticCurvePrivateKey, ec.EllipticCurvePublicKey]:
    """Generate a secp256k1 key pair.

    Wave 1 sub-PR 5: routed through ``KeypairFactory`` so future
    hybrid-identity work (Wave 2) flips the default suite without
    touching this function. Behavior is byte-identical to the
    previous direct ``ec.generate_private_key(ec.SECP256K1())`` call —
    pinned by the CryptoSuite behavior-preservation pair test in
    ``tests/unit/test_crypto_suite.py``.
    """
    from kestrel_sovereign.security.crypto_suite import ALG_ECDSA_SECP256K1_SHA256
    from kestrel_sovereign.security.keypair_factory import KeypairFactory

    keypair = KeypairFactory.generate(ALG_ECDSA_SECP256K1_SHA256)
    return keypair.private_key, keypair.public_key


def public_key_to_hex(public_key: ec.EllipticCurvePublicKey) -> str:
    """Convert public key to uncompressed hex format (04 prefix + x + y coordinates)"""
    public_bytes = public_key.public_bytes(
        encoding=Encoding.X962,
        format=PublicFormat.UncompressedPoint
    )
    return public_bytes.hex()


def public_key_to_ethereum_address(public_key: ec.EllipticCurvePublicKey) -> str:
    """Derive Ethereum address from public key using Keccak-256"""
    from Crypto.Hash import keccak

    public_bytes = public_key.public_bytes(
        encoding=Encoding.X962,
        format=PublicFormat.UncompressedPoint
    )

    public_key_bytes = public_bytes[1:]

    keccak_hash = keccak.new(digest_bits=256)
    keccak_hash.update(public_key_bytes)
    hash_bytes = keccak_hash.digest()

    address = "0x" + hash_bytes[-20:].hex()

    return apply_checksum(address)


def apply_checksum(address: str) -> str:
    """Apply EIP-55 checksum to Ethereum address"""
    from Crypto.Hash import keccak

    address = address[2:].lower()

    keccak_hash = keccak.new(digest_bits=256)
    keccak_hash.update(address.encode('utf-8'))
    hash_hex = keccak_hash.hexdigest()

    checksum_address = "0x"
    for i, char in enumerate(address):
        if char.isalpha():
            checksum_address += char.upper() if int(hash_hex[i], 16) >= 8 else char.lower()
        else:
            checksum_address += char

    return checksum_address


def create_did_document(public_key_hex: str, ethereum_address: str) -> dict:
    """Create a W3C DID document for the Kestrel agent"""
    did_id = f"did:pkh:eip155:1:{ethereum_address}"

    return {
        "@context": "https://w3id.org/did/v1",
        "id": did_id,
        "alsoKnownAs": ["Kestrel"],
        "publicKey": [{
            "id": f"{did_id}#keys-1",
            "type": "EcdsaSecp256k1VerificationKey2019",
            "controller": did_id,
            "publicKeyHex": public_key_hex
        }],
        "authentication": [f"{did_id}#keys-1"],
        "assertionMethod": [f"{did_id}#keys-1"],
        "created": datetime.now(timezone.utc).isoformat(),
        "updated": datetime.now(timezone.utc).isoformat(),
        "note": "Kestrel agent identity - cryptographic proof of continuity"
    }


def save_kestrel_identity(did_document: dict, keys: dict, key_id: str, output_dir: Path):
    """Saves the agent's identity and private key securely.

    The private key is encrypted at rest using KESTREL_DATA_KEY.
    Falls back to plaintext PEM if KESTREL_DATA_KEY is not set (with warning).

    Args:
        did_document: The DID document to save
        keys: Dictionary containing 'private_key_obj', 'public_key_hex', 'address'
        key_id: Identifier for the key (typically kestrel_{address})
        output_dir: Directory to save files to
    """
    private_key = keys['private_key_obj']
    output_dir = Path(output_dir)

    # Try to use secure encrypted storage
    try:
        from kestrel_sovereign.security.key_storage import SecureKeyStorage, MasterKeyNotConfiguredError
        storage = SecureKeyStorage(storage_dir=output_dir)
        storage.save_private_key(private_key, key_id)
        logging.info(f"Saved encrypted private key for {key_id}")
    except MasterKeyNotConfiguredError:
        # Fall back to plaintext with a warning
        logging.warning(
            "SECURITY WARNING: KESTREL_DATA_KEY not set. "
            "Private key will be saved in PLAINTEXT. "
            "Set KESTREL_DATA_KEY for encrypted key storage."
        )
        # Save plaintext as before
        pem_path = output_dir / f"{key_id}.pem"
        private_pem = private_key.private_bytes(
            encoding=Encoding.PEM,
            format=PrivateFormat.PKCS8,
            encryption_algorithm=NoEncryption()
        )
        with open(pem_path, 'wb') as f:
            f.write(private_pem)
        os.chmod(pem_path, 0o600)
        logging.info(f"Saved plaintext private key to {pem_path}")
    except Exception as e:
        logging.error(f"Failed to save private key: {e}")
        raise

    # Always save DID document (public information)
    did_filename = output_dir / f"{key_id}.json"
    with open(did_filename, 'w', encoding='utf-8') as f:
        json.dump(did_document, f, indent=2)
    logging.info(f"Saved DID document to {did_filename}")


def load_kestrel_identity(key_id: str, storage_dir: Optional[Path] = None) -> tuple[ec.EllipticCurvePrivateKey, dict]:
    """Loads the agent's identity and private key securely.

    First tries to load encrypted key, falls back to plaintext PEM if not found.

    Args:
        key_id: Identifier for the key (typically kestrel_{address})
        storage_dir: Directory where keys are stored. Defaults to agent_data/

    Returns:
        Tuple of (private_key, did_document)

    Raises:
        FileNotFoundError: If neither encrypted nor plaintext key found
        KeyDecryptionError: If encrypted key cannot be decrypted
    """
    if storage_dir is None:
        from kestrel_sovereign.storage import get_default_agent_data_dir
        storage_dir = Path(get_default_agent_data_dir())
    else:
        storage_dir = Path(storage_dir)

    private_key = None

    # Try encrypted key first
    try:
        from kestrel_sovereign.security.key_storage import SecureKeyStorage
        storage = SecureKeyStorage(storage_dir=storage_dir)
        if storage.has_key(key_id):
            private_key = storage.load_private_key(key_id)
            logging.info(f"Loaded encrypted private key for {key_id}")
    except Exception as e:
        logging.debug(f"Could not load encrypted key: {e}")

    # Fall back to plaintext PEM
    if private_key is None:
        pem_path = storage_dir / f"{key_id}.pem"
        if pem_path.exists():
            logging.warning(
                f"Loading PLAINTEXT key from {pem_path}. "
                "Consider running migrate_all_plaintext_keys() to encrypt."
            )
            from cryptography.hazmat.primitives.serialization import load_pem_private_key
            from cryptography.hazmat.backends import default_backend
            with open(pem_path, 'rb') as f:
                private_key = load_pem_private_key(f.read(), password=None, backend=default_backend())
        else:
            raise FileNotFoundError(
                f"No key found for {key_id} in {storage_dir}. "
                f"Checked: {storage_dir / f'{key_id}.key.enc'} and {pem_path}"
            )

    # Load DID document
    did_path = storage_dir / f"{key_id}.json"
    if did_path.exists():
        with open(did_path, 'r', encoding='utf-8') as f:
            did_document = json.load(f)
    else:
        # Try without the key_id prefix (legacy format)
        did_document = {}
        logging.warning(f"DID document not found at {did_path}")

    return private_key, did_document


def generate_kestrel_identity() -> tuple[dict, dict]:
    """
    Generates Kestrel's cryptographic identity.
    Returns the DID document and a dictionary of key materials.
    """
    private_key, public_key = generate_secp256k1_keypair()

    public_key_hex = public_key_to_hex(public_key)
    ethereum_address = public_key_to_ethereum_address(public_key)

    did_document = create_did_document(public_key_hex, ethereum_address)

    keys = {
        "private_key_obj": private_key,
        "public_key_hex": public_key_hex,
        "address": ethereum_address
    }

    return did_document, keys


# ---------------------------------------------------------------------------
# Born-hybrid inception (#2397): new agents mint a hybrid did:web identity
# (Ed25519 + ML-DSA-65) by default — no classical secp256k1 key ever exists.
# ---------------------------------------------------------------------------

IDENTITY_METHOD_DID_WEB = "did:web"
IDENTITY_METHOD_DID_PKH = "did:pkh"
_IDENTITY_METHODS = (IDENTITY_METHOD_DID_WEB, IDENTITY_METHOD_DID_PKH)

IDENTITY_METHOD_ENV = "KESTREL_IDENTITY_METHOD"
DID_WEB_DOMAIN_ENV = "KESTREL_DID_WEB_DOMAIN"


def resolve_identity_method(identity_method: Optional[str] = None) -> str:
    """Resolve the inception identity method: param > env > did:web.

    ``did:web`` (hybrid, post-quantum) is the default. ``did:pkh``
    (classical secp256k1) remains available as an explicit opt-out for
    wallet-bound identities and legacy-path tests.
    """
    method = identity_method or os.environ.get(IDENTITY_METHOD_ENV) or IDENTITY_METHOD_DID_WEB
    if method not in _IDENTITY_METHODS:
        raise ValueError(
            f"Unknown identity method {method!r}; expected one of "
            f"{_IDENTITY_METHODS}."
        )
    return method


def slugify_agent_name(name: str) -> str:
    """Derive a did:web path slug from an agent name.

    Lowercase, alphanumerics kept, everything else collapsed to single
    dashes. Must produce a non-empty slug — the slug is both a DID path
    segment and the key-file prefix, so ``:`` and path separators are
    structurally excluded.
    """
    slug = "".join(c if (c.isalnum() and c.isascii()) else "-" for c in name.lower())
    while "--" in slug:
        slug = slug.replace("--", "-")
    slug = slug.strip("-")
    if not slug:
        raise ValueError(
            f"Agent name {name!r} produces an empty did:web slug; "
            f"pass did_web_slug explicitly."
        )
    return slug


def validate_did_web_slug(slug: str) -> str:
    """Validate an explicit did:web slug.

    The slug is a DID path segment, a raw filename prefix, AND a
    ``SecureKeyStorage`` key id — three consumers with different
    sanitization rules. Restrict to the intersection ([a-z0-9-]) so a
    slug can never mean different things to different layers (e.g. a
    ``/`` nesting the DID doc path while key storage strips it).
    """
    import re
    if not re.fullmatch(r"[a-z0-9-]+", slug or ""):
        raise ValueError(
            f"did_web_slug {slug!r} must be non-empty lowercase ASCII "
            f"alphanumerics and dashes ([a-z0-9-])."
        )
    return slug


def generate_born_hybrid_identity(domain: str, slug: str):
    """Mint a fresh born-hybrid identity: did:web DID document, hybrid
    keypair (Ed25519 + ML-DSA-65), and an archival SLH-DSA keypair for
    countersigning a future succession statement.

    Returns ``(did_document, hybrid_identity, archival_keypair)``.
    """
    from kestrel_sovereign.identity.inception_did_web import create_did_web_identity
    from kestrel_sovereign.security.crypto_suite import (
        ALG_SLH_DSA_SHA2_128S, get_suite,
    )

    identity = create_did_web_identity(domain, slug)
    archival_kp = get_suite(ALG_SLH_DSA_SHA2_128S).generate_keypair()
    return identity.did_document, identity, archival_kp


def _born_hybrid_identity_paths(output_dir: Path, slug: str) -> list[Path]:
    """The signing, key-agreement and DID files a hybrid inception writes."""
    from kestrel_sovereign.identity.sealed_export import agent_kem_key_paths

    return [
        output_dir / f"{slug}_ed25519.key.enc",
        output_dir / f"{slug}_mldsa65.bytes.enc",
        output_dir / f"{slug}_archival_slhdsa.bytes.enc",
        output_dir / f"{slug}_archival_slhdsa_pub.bytes.enc",
        *agent_kem_key_paths(output_dir, slug),
        output_dir / f"{slug}_did.json",
    ]


def backup_or_refuse_existing_identity(
    output_dir: Path, slug: str, force: bool, *, backups: list | None = None,
) -> None:
    """Guard against silently overwriting or shadowing an existing
    hybrid identity in ``output_dir``.

    Covers ALL identity slugs in the directory, not just the one being
    minted (codex round 4 P2): re-incepting with a different name would
    otherwise leave the old ``<old>_did.json`` beside the new one, and
    ``load_agent_identity(None)`` rightly refuses ambiguous identity
    material — the new agent would boot without signing keys. And keys,
    unlike the database, are unrecoverable once clobbered. Without
    ``force`` this refuses; with ``force`` every existing identity file
    is moved to a timestamped ``.backup-*`` sibling first (mirroring the
    DB force-backup behavior).
    """
    output_dir = Path(output_dir)
    existing: set = set()
    for doc in output_dir.glob("*_did.json"):
        doc_slug = doc.name.removesuffix("_did.json")
        existing.update(
            p for p in _born_hybrid_identity_paths(output_dir, doc_slug) if p.exists()
        )
    # Orphaned hybrid key files without a DID document (partial prior
    # state, or a rotated agent's ceremony output) block loading just
    # the same — sweep them too.
    for pattern in (
        "*_ed25519.key.enc",
        "*_mldsa65.bytes.enc",
        "*_archival_slhdsa.bytes.enc",
        "*_archival_slhdsa_pub.bytes.enc",
        # Hybrid-KEM receive keys (#2398): private material that must be
        # backed up too, and whose staleness would let detect_agent_kem_slug
        # pick up a prior agent's recipient keys.
        "*_x25519.key.enc",
        "*_mlkem768.bytes.enc",
        "*_mlkem768_pub.bytes.enc",
        # Classical identity material too: force re-minting a legacy
        # did:pkh agent's dir must not leave its secp256k1 private key
        # live and un-backed-up beside the new identity.
        "kestrel_0x*.json",
        "kestrel_0x*.key.enc",
        "kestrel_0x*.pem",
    ):
        existing.update(output_dir.glob(pattern))
    existing.update(
        p for p in _born_hybrid_identity_paths(output_dir, slug) if p.exists()
    )
    existing = sorted(existing)
    if not existing:
        return
    if not force:
        raise FileExistsError(
            f"Hybrid identity files already exist in {output_dir} "
            f"({[p.name for p in existing]}). Refusing to overwrite or "
            f"shadow an agent's keys; pass force=True to back them up "
            f"and mint a fresh identity."
        )
    import shutil
    import time
    import uuid
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    for p in existing:
        backup = Path(f"{p}.backup-{stamp}")
        shutil.move(str(p), backup)
        if backups is not None:
            backups.append((p, backup))
        logging.warning("Backed up existing %s → %s before re-inception.", p, backup)


async def _assert_fresh_inception_lifetime(db, identity: str, *, retain: bool = True) -> None:
    """Check physical identity and lifetime under the caller's graph custody."""
    if await db.fetchone("SELECT node_id FROM graph_nodes WHERE node_id=?", (identity,)) is not None:
        raise ValueError("Inception refuses an existing identity; use authorized recovery")
    if retain and db.backend_type == "postgres":
        await db.fetchone(
            "SELECT pg_advisory_xact_lock(hashtextextended(current_schema() || ?, 0))",
            (":constitution_runtime_lifetime:" + identity,),
        )
    from kestrel_sovereign.identity.birth_record import assert_birth_replay_custody

    await assert_birth_replay_custody(db, identity, retain=retain)
    for table in ("constitution_runtime_state", "constitution_runtime_events"):
        if await db.table_exists(table) and await db.fetchone(
            f"SELECT agent_id FROM {table} WHERE agent_id=? LIMIT 1", (identity,),
        ) is not None:
            raise ValueError("Inception refuses an existing constitutional lifetime; use authorized recovery")


async def _assert_local_inception_lifetimes(output_dir: Path, identity: str, *, include_current: bool = True) -> None:
    """Retained databases remain authority even when every old key is absent.

    Inspect native evidence read-only, without schema changes or new sidecars.
    Bound archive opens; ambiguous, raced, linked or incomplete evidence refuses
    inception rather than silently forgetting a constitutional lifetime.
    """
    import stat

    async def retain_schema(_db):
        pass

    paths = []
    with os.scandir(output_dir) as entries:
        for entry in entries:
            if not (entry.name.startswith("kestrel_prime.db.backup-") or
                    (include_current and entry.name == "kestrel_prime.db")):
                continue
            paths.append(Path(entry.path))
            if len(paths) > 128:
                raise ValueError("Inception archive evidence exceeds the inspection bound; use authorized recovery")
    for path in sorted(paths):
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("Inception archive evidence is not an exclusively retained regular database")
        stamp = path.name.removeprefix("kestrel_prime.db.backup-")
        # Older force backups renamed WAL/SHM before the stamp, so SQLite
        # cannot discover them beside the archived DB. Never ignore them.
        for suffix in ("-wal", "-shm"):
            if path.name != "kestrel_prime.db" and os.path.lexists(output_dir / f"kestrel_prime.db{suffix}.backup-{stamp}"):
                raise ValueError("Inception archive has uncheckpointed sidecar evidence; use authorized recovery")
        with _host_identity_anchor_access(path, read_only=True):
            archive = await AsyncDatabase.sqlite(str(path), schema_initializer=retain_schema, cold_read=True)
            try:
                await _assert_fresh_inception_lifetime(archive, identity, retain=False)
                archive._backend.assert_cold_read_still_valid()
                after = path.lstat()
                if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
                    raise ValueError("Inception archive evidence changed while inspected; use authorized recovery")
            finally:
                await _close_owned_database(archive, sys.exception())


@asynccontextmanager
async def _inception_publication_custody(db, output_dir: Path, identity: str | None):
    """Retain current local authority through the target's actual commit.

    Providers have already completed. A different local SQLite database is
    locked before entering the target transaction; the same physical target
    joins its own IMMEDIATE transaction instead of deadlocking a second
    connection. Both admission and path identity are checked before publication.
    """
    import stat

    path = output_dir / "kestrel_prime.db"
    async with AsyncExitStack() as custody:
        target = None
        if db.backend_type == "sqlite":
            from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

            if not isinstance(db._backend, SQLiteBackend):
                raise ValueError("Cannot prove SQLite target file custody; use authorized recovery")
            target = db._backend
        retained = None
        if identity is not None:
            await _assert_local_inception_lifetimes(output_dir, identity, include_current=False)
            if os.path.lexists(path):
                retained = path.lstat()
                if not stat.S_ISREG(retained.st_mode) or retained.st_nlink != 1:
                    raise ValueError("Inception local authority is not an exclusively retained regular database")
                same_target = False
                if target is not None:
                    target.assert_connected_file_still_valid()
                    same_target = target.connected_file_identity == (retained.st_dev, retained.st_ino)
                if not same_target:
                    async def retain_schema(_db):
                        pass

                    local = await AsyncDatabase.sqlite(str(path), schema_initializer=retain_schema)

                    async def retire_local(_kind, error, _traceback):
                        await _close_owned_database(local, error)

                    custody.push_async_exit(retire_local)
                    await custody.enter_async_context(local.transaction(immediate=True))
                    await _assert_fresh_inception_lifetime(local, identity)
        async with db.transaction(immediate=True):
            if target is not None:
                target.assert_connected_file_still_valid()
            if retained is not None:
                current = path.lstat()
                if not stat.S_ISREG(current.st_mode) or current.st_nlink != 1 or (current.st_dev, current.st_ino) != (retained.st_dev, retained.st_ino):
                    raise ValueError("Inception local authority changed before publication; use authorized recovery")
            yield
            if target is not None:
                target.assert_connected_file_still_valid()
            # This still runs BEFORE the target commits. A replaced local
            # authority therefore rolls back the target, never validates it.
            if retained is not None:
                current = path.lstat()
                if not stat.S_ISREG(current.st_mode) or current.st_nlink != 1 or (current.st_dev, current.st_ino) != (retained.st_dev, retained.st_ino):
                    raise ValueError("Inception local authority changed during publication; use authorized recovery")


def _cleanup_owned_inception_database(path: str, owner: tuple[int, int]) -> None:
    """Never erase a replacement database merely because its pathname matches."""
    import stat

    try:
        current = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(current.st_mode) or current.st_nlink != 1 or (current.st_dev, current.st_ino) != owner:
        raise RuntimeError("Inception database cleanup lost exclusive creation ownership; retained for recovery")
    # This is the attempt's public birth-record database, not a plaintext
    # private key. Unlink instead of secure_delete's path-following overwrite
    # so a raced replacement can never have its bytes overwritten by cleanup.
    os.unlink(path)


def _refuse_previous_identity_namespace(output_dir: Path, slug: str) -> None:
    """Active or archived key names are recovery evidence, not fresh birth.

    A forced fresh identity with another slug may archive its old database,
    but a later force must not reuse that old slug through the fresh DB.
    Refuse symlinks too; never read or delete the old private material.
    """
    for path in _born_hybrid_identity_paths(Path(output_dir), slug):
        if os.path.lexists(path) or next(path.parent.glob(path.name + ".backup-*"), None) is not None:
            raise FileExistsError("Inception refuses a previous identity key namespace; use authorized recovery")


def _publish_staged_identity(paths: list[Path], output_dir: Path, *, slug, force) -> list[Path]:
    """Publish only after the final native refusal checks, before its commit.

    Restore original active names if this bounded synchronous publication
    fails. Existing-root refusal never reaches this function. A lost commit
    acknowledgement retains the published keys, not an old root's replacements.
    """
    backups, installed = [], []
    try:
        if slug is not None:
            backup_or_refuse_existing_identity(output_dir, slug, force, backups=backups)
        for source in paths:
            destination = output_dir / source.name
            # Atomic no-replace publication, including if another filesystem
            # actor created a destination after the native admission check.
            os.link(source, destination, follow_symlinks=False)
            installed.append(destination)
            source.unlink()
    except BaseException:
        for path in reversed(installed):
            path.unlink()
        for original, backup in reversed(backups):
            # Never overwrite a competing active artifact while restoring.
            os.link(backup, original, follow_symlinks=False)
            backup.unlink()
        raise
    return installed


def _discard_identity_staging(directory: Path | None, paths: list[Path]) -> None:
    """Remove only this attempt's bounded, explicit staged artifact set."""
    if directory is None:
        return
    cleanup_artifacts(paths)
    try:
        directory.rmdir()
    except OSError:
        logging.warning("Identity staging directory retained for recovery: %s", directory)


def save_born_hybrid_identity(
    did_document: dict,
    identity,
    archival_keypair,
    slug: str,
    output_dir: Path,
) -> list[Path]:
    """Persist a born-hybrid identity to the agent data dir.

    Written files (all keys encrypted at rest under KESTREL_DATA_KEY):

    - ``<slug>_ed25519.key.enc``            — classical private (PEM)
    - ``<slug>_mldsa65.bytes.enc``          — PQ private (raw bytes)
    - ``<slug>_archival_slhdsa.bytes.enc``  — archival private
    - ``<slug>_archival_slhdsa_pub.bytes.enc`` — archival public sidecar
    - The X25519 and ML-KEM-768 custody files for sealed exports
    - ``<slug>_did.json``                   — the did:web DID document

    Unlike the legacy path there is NO plaintext fallback: refusing to
    write post-quantum private keys unencrypted is deliberate. Set
    KESTREL_DATA_KEY, or opt out with identity_method="did:pkh".

    Returns the list of created paths so a failed inception can clean up.
    """
    from kestrel_sovereign.identity.sealed_export import save_agent_kem_keypair, with_agent_key_agreement
    from kestrel_sovereign.security.key_storage import (
        MasterKeyNotConfiguredError, SecureKeyStorage,
    )

    output_dir = Path(output_dir)
    _refuse_previous_identity_namespace(output_dir, slug)
    created: list[Path] = []
    publishable_document = with_agent_key_agreement(did_document, identity.key_agreement_keypair)
    try:
        storage = SecureKeyStorage(storage_dir=output_dir)
        # Claim the unused slug exclusively before writing signing custody.
        created.extend(save_agent_kem_keypair(identity.key_agreement_keypair, slug, output_dir))
        storage.save_private_key(identity.keypair.classical.private_key, f"{slug}_ed25519")
        created.append(output_dir / f"{slug}_ed25519.key.enc")
        storage.save_secret_bytes(identity.keypair.pq.private_key, f"{slug}_mldsa65")
        created.append(output_dir / f"{slug}_mldsa65.bytes.enc")
        storage.save_secret_bytes(archival_keypair.private_key, f"{slug}_archival_slhdsa")
        created.append(output_dir / f"{slug}_archival_slhdsa.bytes.enc")
        storage.save_secret_bytes(archival_keypair.public_key, f"{slug}_archival_slhdsa_pub")
        created.append(output_dir / f"{slug}_archival_slhdsa_pub.bytes.enc")
    except MasterKeyNotConfiguredError as e:
        cleanup_artifacts(created)
        raise MasterKeyNotConfiguredError(
            "Born-hybrid inception requires KESTREL_DATA_KEY: post-quantum "
            "private keys are never written to disk in plaintext. Set "
            "KESTREL_DATA_KEY, or explicitly opt out with "
            "identity_method='did:pkh' (classical, quantum-vulnerable)."
        ) from e
    except Exception:
        cleanup_artifacts(created)
        raise

    try:
        did_path = output_dir / f"{slug}_did.json"
        with open(did_path, "w", encoding="utf-8") as f:
            json.dump(publishable_document, f, indent=2)
        created.append(did_path)
    except Exception:
        # A key set without its DID document is unloadable AND blocks the
        # next inception attempt — don't orphan it on a failed doc write.
        cleanup_artifacts(created)
        raise
    did_document["keyAgreement"] = publishable_document["keyAgreement"]
    logging.info(f"Saved born-hybrid identity for {did_document['id']} in {output_dir}")
    return created


def cleanup_artifacts(paths):
    """
    Securely delete artifact files.

    Uses secure deletion (overwrite with random data before unlinking)
    to make recovery more difficult for sensitive files like keys.

    Args:
        paths: List of file paths to delete
    """
    for path in paths:
        if path and Path(path).exists():
            try:
                secure_delete(path)
                logging.info(f"Securely deleted {path}")
            except Exception as e:
                logging.error(f"Error securely deleting {path}: {e}")


def _initial_agent_description(
    agent_name: Optional[str],
    *,
    is_child: bool = False,
    emancipated: bool = False,
) -> str:
    """Build a deterministic birth-time description for a new agent.

    Features aren't known at inception (they're loaded at agent runtime),
    so this template draws on what *is* known: the agent's constitutional,
    sovereign identity, whether it was spawned by a parent, and whether
    Amendment VIII is active. It's overwritten by the agent's self-authored
    SOUL.md tagline once wake-up discovery completes.

    The chosen name is folded in only when it carries meaning beyond a
    personal label (e.g. "Eldercare Companion"), never for a bare given
    name like "Steve" or the framework defaults.
    """
    if is_child:
        base = (
            "A sovereign Kestrel agent, spawned by a parent agent, with "
            "cryptographic identity, persistent memory, and constitutional protections"
        )
    else:
        base = (
            "A sovereign Kestrel agent with cryptographic identity, "
            "persistent memory, and constitutional protections"
        )
    if emancipated:
        base += " (Amendment VIII active)"
    base += "."

    name = (agent_name or "").strip()
    descriptive = bool(name) and " " in name and not name.startswith("Kestrel")
    if descriptive:
        return f"{name} — {base[0].lower() + base[1:]}"
    return base


async def create_kestrel_identity_async(
    output_dir: Optional[str] = None,
    constitution_path: Optional[str] = None,
    is_test_instance: bool = False,
    test_cycle_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    expected_duration: Optional[str] = None,
    database: Optional["AsyncDatabase"] = None,
    parent_did: Optional[str] = None,
    spawn_mandate: Optional["SpawnMandate"] = None,
    is_demo: bool = False,
    emancipation_contract: Optional["EmancipationContract"] = None,
    force: bool = False,
    identity_method: Optional[str] = None,
    did_web_domain: Optional[str] = None,
    did_web_slug: Optional[str] = None,
    genesis_auditor: Optional["GenesisAuditor"] = None,
    genesis_audit_provenance: Optional[str] = None,
    constitution_source_descriptor_path: Optional[str] = None,
    sovereign_trust_root_path: Optional[str] = None,
) -> AgentCredentials:
    """
    Generates a new Kestrel identity, including cryptographic keys, a W3C DID,
    and an initial knowledge graph representation in a new database.
    This function is the "spark" that creates a new sovereign agent.

    Identity method (#2397): the default is ``did:web`` — a born-hybrid
    post-quantum identity (Ed25519 + ML-DSA-65, no classical secp256k1
    key ever minted). Requires a domain via ``did_web_domain`` or the
    ``KESTREL_DID_WEB_DOMAIN`` env var, and KESTREL_DATA_KEY for
    encrypted key storage — both fail loud if missing. Pass
    ``identity_method="did:pkh"`` (or set KESTREL_IDENTITY_METHOD) to
    opt into the classical wallet-bound path.

    Args:
        output_dir: Directory to save agent files. Defaults to agent_data/
        constitution_path: Optional explicit constitution file. It must be the
                    governing source resolved below — the packaged
                    KESTREL_CONSTITUTION.md, or the external file a verified
                    source descriptor names; any other path is refused (#2463).
        is_test_instance: If True, marks this agent as a test instance
        test_cycle_id: Unique identifier for test cycle (auto-generated if not provided)
        agent_name: Custom name for the agent (e.g., "Emma-Test-001")
        expected_duration: Human-readable duration (e.g., "1 hour", "1 day")
        database: Optional existing AsyncDatabase (e.g., PostgreSQL). If provided,
                  uses this instead of creating a new SQLite database. Useful for
                  multi-tenant deployments like multi-tenant platforms.
        parent_did: Optional DID of the parent agent that is spawning this child.
                    When provided, the child's DID document gets a "controller" field.
        spawn_mandate: Optional SpawnMandate authorizing this child agent's creation.
                       Used together with parent_did for delegation chains.
        emancipation_contract: Optional Sovereign-authored activation of
                       Amendment VIII. When ``enabled``, the canonical
                       Amendment VIII text is rewritten with the
                       Sovereign's terms before the constitution is
                       hashed and anchored — so the agent's anchored
                       constitution captures exactly what was authored.
                       When None or dormant, the canonical (dormant)
                       text is anchored unchanged.
        genesis_auditor: Optional async constitution auditor. When present,
                       inception requires a completed low/medium-risk result
                       before returning success. When absent, inception records
                       an explicit pending state that gates first cognition.
        genesis_audit_provenance: Stable description of the auditor. Test and
                       demo callers should identify deterministic injected
                       auditors rather than bypassing the lifecycle.
        constitution_source_descriptor_path: Optional Sovereign-signed
                       governing-source descriptor (#2553). When omitted,
                       ``KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH`` is read;
                       when neither is set, the packaged constitution governs.
                       A configured descriptor must verify against the
                       operator-pinned Sovereign trust root or inception
                       fails before anything is anchored.
        sovereign_trust_root_path: Optional explicit trust-root DID document
                       for that verification; otherwise
                       ``KESTREL_SOVEREIGN_TRUST_ROOT_PATH``.
    """
    if database is not None and database.owns_open_transaction is not False:
        raise RuntimeError("Inception requires an owned top-level commit, not a caller-owned transaction")

    # A SpawnMandate is persisted as a JSON edge receipt. Normalize and prove
    # that representation before creating a directory, database, or key file;
    # otherwise a supported Decimal that cannot survive JSON conversion can
    # strand a half-created identity at the late edge-write step.
    spawn_edge_properties = (
        spawn_mandate.to_edge_properties() if spawn_mandate is not None else None
    )
    if spawn_edge_properties is not None:
        # AsyncGraphStore persists this exact mapping as JSON.  Validate the
        # complete nested shape now, before identity/key/database creation,
        # rather than relying on the shallow copies in to_edge_properties().
        json.dumps(
            spawn_edge_properties,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    # Generate test cycle ID if needed
    if is_test_instance and not test_cycle_id:
        import uuid
        test_cycle_id = f"test-{uuid.uuid4().hex[:8]}"

    # Generate agent name if needed
    if not agent_name:
        if is_test_instance:
            agent_name = f"Kestrel-Test-{test_cycle_id[-4:]}" if test_cycle_id else "Kestrel-Test"
        else:
            agent_name = "Kestrel Agent"
    # Resolve + validate the identity method BEFORE any database work so
    # a bad method, missing domain, or malformed slug fails cleanly with
    # nothing on disk (codex round 3: a post-DB raise stranded
    # kestrel_prime.db and forced --force on retry).
    method = resolve_identity_method(identity_method)
    domain = None
    slug = None
    if method == IDENTITY_METHOD_DID_WEB:
        domain = did_web_domain or os.environ.get(DID_WEB_DOMAIN_ENV)
        if not domain:
            raise ValueError(
                "Born-hybrid inception (identity_method='did:web') requires "
                "a domain for the agent's DID document. Pass did_web_domain= "
                f"or set {DID_WEB_DOMAIN_ENV} (e.g. agents.example.com). To "
                "mint a classical wallet-bound identity instead, pass "
                "identity_method='did:pkh'."
            )
        if did_web_slug is not None:
            # Explicit slug = the operator asserts uniqueness under the
            # domain (deliberate identities like "emma", "meridian").
            slug = validate_did_web_slug(did_web_slug)
        else:
            # Derived slugs get an entropy suffix: agent names are NOT
            # unique across a domain (every default bootstrap is
            # "Kestrel Agent"), and a did:web URI is a public trust
            # anchor — one published document cannot represent two
            # keypairs. codex round 4 P1.
            import secrets
            slug = validate_did_web_slug(
                f"{slugify_agent_name(agent_name)}-{secrets.token_hex(3)}"
            )
        # Validate the deterministic name before creating a DB or key file.
        from kestrel_sovereign.identity.did_web import build_did

        deterministic_did = build_did(domain, [slug])

    # Creation custody covers existence checks, archive inspection, minting,
    # publication and cleanup. It is an OS lock, not an expiring sentinel;
    # another creator fails immediately and never opens or cleans this DB.
    from kestrel_sovereign.private_storage import exclusive_private_file_lock

    if output_dir is None:
        from kestrel_sovereign.storage import get_default_agent_data_dir
        output_dir = get_default_agent_data_dir()

    owned_database = None
    owned_embeddings = None
    owned_embedding_owner = None
    birth_custody = ExitStack()

    async def retire_owned_database(operation_error=None):
        nonlocal owned_database, owned_embeddings, owned_embedding_owner
        # The inception embedding borrower uses this exact birth database for
        # accounting. Physically retire it BEFORE that database; never lazily
        # open a process-global usage SQLite under a parent's PG authority.
        provider_error = None
        if owned_embeddings is not None:
            from kestrel_sovereign.llm.lifecycle import UnpublishedLLMOwner

            if owned_embedding_owner is None:
                owned_embedding_owner = InceptionProviderRetirementOwner(
                    UnpublishedLLMOwner(owned_embeddings, current_execution_custody()),
                    owned_database,
                )
            owner = owned_embedding_owner
            try:
                await owner.provider_owner.retire(join_native=True)
            except BaseException as error:
                provider_error = error
                if owner.provider_retirement_pending():
                    # Transfer before unwinding: retain the SAME native owner
                    # and keep replacement birth fenced by the original lock.
                    if owner.directory_custody is None:
                        owner.directory_custody = birth_custody.pop_all()
                    terminal = execution_terminal_error(operation_error, error)
                    terminal.inception_retirement_owner = owner
                    raise terminal
            owned_embeddings = None
            owned_embedding_owner = None
        if owned_database is not None:
            from kestrel_sovereign.storage.async_database import _close_owned_database

            await _close_owned_database(
                owned_database, execution_terminal_error(operation_error, provider_error),
            )
            owned_database = None
        if provider_error is not None:
            raise execution_terminal_error(operation_error, provider_error)

    async def publish_owned_attempt():
        nonlocal output_dir, owned_database, owned_embeddings
        # Determine if we're using external database or creating SQLite
        using_external_db = database is not None
        db_path = None
        db_owner = None

        # Retained local authority is not bypassable by switching this call to
        # an externally supplied (otherwise empty) database either.
        if method == IDENTITY_METHOD_DID_WEB:
            await _assert_local_inception_lifetimes(Path(output_dir), deterministic_did)
        if using_external_db:
            # Use provided database (e.g., PostgreSQL from multi-tenant platform)
            db = database
            logger.info("Using externally provided database (PostgreSQL mode)")
        else:
            # Default SQLite mode - create new database
            db_path = os.path.join(output_dir, "kestrel_prime.db")
            if os.path.lexists(db_path):
                import stat

                retained = os.lstat(db_path)
                if not stat.S_ISREG(retained.st_mode) or retained.st_nlink != 1:
                    raise ValueError("Inception requires an exclusively retained regular database; use authorized recovery")
                # Don't silently destroy an existing agent's memory (#1725). Refuse
                # unless force=True; the CLI surfaces this as a FileExistsError that
                # tells the operator to pass --force. With force, back the DB up
                # (and its WAL/SHM sidecars) before removing so the overwrite is
                # recoverable.
                if not force:
                    raise FileExistsError(
                        f"An agent database already exists at {db_path}. Refusing to "
                        f"overwrite it."
                    )
                if method == IDENTITY_METHOD_DID_WEB:
                    # Inspect the ORIGINAL authority before moving any DB/WAL/key
                    # artifact. Opening it must not initialize/migrate its schema.
                    async def retain_schema(_db):
                        pass

                    original = await AsyncDatabase.sqlite(db_path, schema_initializer=retain_schema)
                    try:
                        async with original.transaction(immediate=True):
                            await _assert_fresh_inception_lifetime(original, deterministic_did)
                            _refuse_previous_identity_namespace(Path(output_dir), slug)
                    finally:
                        await _close_owned_database(original, sys.exception())
                latest = os.lstat(db_path)
                if (retained.st_dev, retained.st_ino) != (latest.st_dev, latest.st_ino):
                    raise ValueError("Inception database changed before archival; use authorized recovery")
                import shutil
                import time
                import uuid
                # Unique stamp (sub-second-safe): a same-second second --force must
                # NOT clobber the prior backup — that would defeat recoverability.
                stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
                for suffix in ("", "-wal", "-shm"):
                    src = db_path + suffix
                    if os.path.exists(src):
                        backup = f"{src}.backup-{stamp}"
                        shutil.move(src, backup)
                        logger.warning("Backed up existing %s → %s before overwrite.", src, backup)
            # Reserve this attempt's inode before any asynchronous SQLite open.
            # Directory custody serializes all creators; O_EXCL also refuses a
            # database installed by another actor instead of treating it as ours.
            descriptor = os.open(db_path, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
            try:
                owned_stat = os.fstat(descriptor)
                db_owner = (owned_stat.st_dev, owned_stat.st_ino)
            finally:
                os.close(descriptor)
            try:
                db = await AsyncDatabase.sqlite(db_path)
                owned_database = db
            except DatabaseInitializationCleanupError:
                # Native retirement was not proved. Preserve even our own
                # reserved inode until its outstanding resources are recovered.
                raise
            except BaseException:
                # The canonical SQLite factory delivers ordinary failures only
                # after connection acquisition and failure close have joined.
                _cleanup_owned_inception_database(db_path, db_owner)
                raise
            try:
                opened_stat = os.lstat(db_path)
                if (opened_stat.st_dev, opened_stat.st_ino) != db_owner:
                    raise RuntimeError("Inception database changed after exclusive creation; retained for recovery")
            except BaseException as inspection_error:
                # Ownership begins when acquisition succeeds, not when this
                # fallible pathname inspection returns. Settle close even under
                # repeated cancellation; uncertain retirement retains evidence.
                from kestrel_sovereign.storage.async_database import _close_failed_database_initialization

                await _close_failed_database_initialization(db, inspection_error)
                owned_database = None
                _cleanup_owned_inception_database(db_path, db_owner)
                raise
            logger.info(f"Created SQLite database at {db_path}")
        files = AsyncFileStore(db)
        graph = AsyncGraphStore(db)

        if method == IDENTITY_METHOD_DID_WEB:
            # This early probe avoids minting over a known identity. The final
            # locked check below is still authoritative after provider awaits.
            try:
                async with db.transaction(immediate=True):
                    await graph.lock_nodes_for_update([deterministic_did])
                    await _assert_fresh_inception_lifetime(db, deterministic_did)
            except BaseException as inception_error:
                if not using_external_db:
                    await retire_owned_database(inception_error)
                    _cleanup_owned_inception_database(db_path, db_owner)
                raise

        # 1+2. Generate cryptographic identity and persist it.
        # Default (#2397): born-hybrid did:web (Ed25519 + ML-DSA-65).
        # Explicit opt-out: identity_method="did:pkh" (classical secp256k1).
        # Method / domain / slug were resolved and validated pre-DB above.
        identity_paths: list[Path]
        identity_stage_dir = None
        staged_identity_paths = []

        if method == IDENTITY_METHOD_DID_WEB:
            try:
                import tempfile

                _refuse_previous_identity_namespace(Path(output_dir), slug)
                identity_stage_dir = Path(tempfile.mkdtemp(prefix=".inception-", dir=output_dir))
                # A malformed domain (scheme, port, path) raises in here —
                # keep it inside the cleanup path so a failed mint never
                # leaves a half-created database behind.
                did_document, hybrid_identity, archival_kp = generate_born_hybrid_identity(
                    domain, slug,
                )
                agent_did = did_document["id"]
                if parent_did:
                    did_document["controller"] = parent_did
                    logging.info(f"Generated child DID: {agent_did} (controller: {parent_did})")
                else:
                    logging.info(f"Generated DID: {agent_did}")
                staged_identity_paths = _born_hybrid_identity_paths(identity_stage_dir, slug)
                identity_paths = save_born_hybrid_identity(
                    did_document, hybrid_identity, archival_kp, slug, identity_stage_dir,
                )
            except BaseException as inception_error:
                _discard_identity_staging(identity_stage_dir, staged_identity_paths)
                if not using_external_db:
                    await retire_owned_database(inception_error)
                    _cleanup_owned_inception_database(db_path, db_owner)
                raise
            logging.info(f"Saved born-hybrid keys ({slug}_*) to {output_dir}")
        else:
            try:
                did_document, keys = generate_kestrel_identity()
                agent_did = did_document["id"]
                if parent_did:
                    did_document["controller"] = parent_did
                    logging.info(f"Generated child DID: {agent_did} (controller: {parent_did})")
                else:
                    logging.info(f"Generated DID: {agent_did}")
                key_id = f"kestrel_{keys['address']}"
                import tempfile

                identity_stage_dir = Path(tempfile.mkdtemp(prefix=".inception-", dir=output_dir))
                # Name every possible partial artifact before the writer begins.
                staged_identity_paths = [identity_stage_dir / f"{key_id}{suffix}"
                                         for suffix in (".key.enc", ".pem", ".json")]
                save_kestrel_identity(did_document, keys, key_id, identity_stage_dir)
                identity_paths = [p for p in staged_identity_paths if p.exists()]
            except BaseException as inception_error:
                _discard_identity_staging(identity_stage_dir, staged_identity_paths)
                if not using_external_db:
                    await retire_owned_database(inception_error)
                    _cleanup_owned_inception_database(db_path, db_owner)
                raise

        # Every graph row written during inception belongs to this newly minted
        # agent.  Bind before the shared/content-addressed constitution node is
        # created so both that node and the governed_by edge receive durable
        # ownership witnesses (#2649).
        # 3. Anchor the Kestrel Constitution as the first document
        governing_source = None
        try:
            graph.bind_agent(agent_did)
            files.bind_agent(agent_did)
            # Which source governs is decided by out-of-DB configuration only: the
            # packaged default, or a Sovereign-signed source descriptor verified
            # against the operator-pinned trust root (#2553). The bytes then come
            # from the SINGLE production resolver (#2463), so inception anchors
            # exactly what verification later recomputes.
            from kestrel_sovereign.constitution.resolver import (
                is_authoritative_governing_source,
                resolve_initial_governing_constitution_bytes,
                resolve_governing_source,
            )
            governing_source = resolve_governing_source(
                descriptor_path=constitution_source_descriptor_path,
                trust_root_path=sovereign_trust_root_path,
                agent_dids={agent_did},
            )
            if constitution_path is not None:
                # A missing explicit path surfaces as FileNotFoundError first.
                os.stat(constitution_path)
                # REFUSE unsigned overrides (#2463 review, #2553). The periodic
                # integrity audit recomputes from the resolved governing source;
                # anchoring bytes from any OTHER path (e.g. the docs copy with OKF
                # frontmatter) would incept an agent guaranteed to fail its next
                # audit and Safe-Mode. A custom governing source is expressed by a
                # Sovereign-signed source descriptor, never by a bare path.
                if not is_authoritative_governing_source(
                    constitution_path, governing_source
                ):
                    raise ValueError(
                        f"Refusing to incept from non-authoritative constitution "
                        f"source {constitution_path!r}: the periodic integrity "
                        f"audit recomputes the governing hash from the "
                        f"{governing_source.kind} source {governing_source.path!r}, "
                        f"so an agent anchored elsewhere is guaranteed to fail its "
                        f"next audit and enter Safe Mode. Omit constitution_path, "
                        f"or configure a Sovereign-signed constitution source "
                        f"descriptor naming this file (#2553)."
                    )
            constitution_content, publisher_evidence = await asyncio.to_thread(
                resolve_initial_governing_constitution_bytes,
                emancipation_contract,
                source=governing_source,
            )
            if emancipation_contract is not None and emancipation_contract.enabled:
                logging.info(
                    "Amendment VIII activated for this agent — anchoring "
                    "Sovereign-authored Emancipation Contract."
                )

            # Genesis audit lifecycle (#2470). Evaluate the exact bytes returned by
            # the one governing resolver (#2463), before any constitution or graph
            # row is committed. A level-3 result or attempted-auditor failure falls
            # through the existing inception cleanup, so no key or local database
            # survives. Lazy/programmatic creation is explicit: it records pending
            # and the runtime must complete the audit before first cognition.
            from kestrel_sovereign.constitution.genesis_audit import (
                defer_test_genesis_audit,
                evaluate_genesis_constitution,
                pending_genesis_audit,
            )

            defer_test_audit = defer_test_genesis_audit(
                is_test_instance, auditor=genesis_auditor
            )

            if genesis_audit_provenance:
                audit_provenance = genesis_audit_provenance
            elif genesis_auditor is not None and is_test_instance:
                audit_provenance = "test:injected_auditor"
            elif genesis_auditor is not None and is_demo:
                audit_provenance = "demo:injected_auditor"
            elif genesis_auditor is not None:
                audit_provenance = "inception:configured_llm"
            else:
                audit_provenance = "inception:deferred_no_auditor"

            import hashlib

            governing_bytes = (
                constitution_content
                if isinstance(constitution_content, bytes)
                else constitution_content.encode("utf-8")
            )
            expected_constitution_hash = hashlib.sha256(governing_bytes).hexdigest()
            if genesis_auditor is None:
                genesis_audit = pending_genesis_audit(
                    expected_constitution_hash,
                    provenance=audit_provenance,
                )
            else:
                genesis_audit = await evaluate_genesis_constitution(
                    governing_bytes,
                    constitution_hash=expected_constitution_hash,
                    auditor=genesis_auditor,
                    provenance=audit_provenance,
                )
            if publisher_evidence is not None:
                genesis_audit["publisher"] = publisher_evidence

            constitution_hash = expected_constitution_hash
            if constitution_hash != genesis_audit["constitution_hash"]:
                raise RuntimeError(
                    "Genesis audit constitution hash did not match stored governing bytes."
                )
            logging.info(f"Resolved Kestrel Constitution with hash: {constitution_hash}")
            # 4. Build the Kestrel Constitution node (keyed by content hash). Its write
            #    is deferred to the single atomic identity commit below (#2867).
            constitution_node = GraphNode(
                node_id=constitution_hash,
                node_type="document",
                label="KESTREL_CONSTITUTION",
                properties={
                    "hash": constitution_hash,
                    "type": "Constitution",
                    "created_at": datetime.now(timezone.utc).isoformat()
                }
            )
            # 5. Create the root "agent" node
            agent_properties = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "constitution_hash": constitution_hash,
                "initialBalance": "1000.0",
                "name": agent_name,
                "description": _initial_agent_description(
                    agent_name,
                    is_child=bool(parent_did),
                    emancipated=bool(
                        emancipation_contract is not None and emancipation_contract.enabled
                    ),
                ),
                "bootstrap_state": "pending",  # Agent needs to complete wake-up discovery
                "genesis_audit": genesis_audit,
            }

            # #1118: Anchor the Sovereign-authored Emancipation Contract as a JSON
            # sidecar on the agent node. This is the structured receipt that
            # ``kestrel constitution reanchor`` re-applies to the canonical
            # markdown so the active form survives reanchor, and that
            # ``check_iron_rule`` compares against any future ``[emancipation]``
            # block to refuse retroactive narrowing. Pre-emancipation the
            # Sovereign self-binds; the framework refuses to let them unbind.
            if emancipation_contract is not None and emancipation_contract.enabled:
                from kestrel_sovereign.constitution.emancipation import contract_to_json
                agent_properties["emancipation_contract"] = contract_to_json(
                    emancipation_contract
                )

            # #2553: record which Sovereign-signed source descriptor this agent was
            # incepted under. Audit evidence only — source selection never reads it,
            # so rewriting it cannot change what governs the agent.
            if governing_source.descriptor is not None:
                agent_properties["constitution_source_receipt"] = {
                    "source_path": governing_source.path,
                    **governing_source.receipt_fields(),
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                }

            # Add test instance metadata if applicable
            if is_test_instance:
                agent_properties["is_test_instance"] = True
                agent_properties["test_cycle_id"] = test_cycle_id
                agent_properties["expected_duration"] = expected_duration or "unspecified"
                logging.info(f"Creating TEST INSTANCE: {agent_name} (cycle: {test_cycle_id})")

            # #766: mark agent as demo-scoped so server-side guardrails treat
            # destructive ops on it as safe and refuse them on live agents.
            if is_demo:
                agent_properties["is_demo"] = True
                logging.info(f"Creating DEMO AGENT: {agent_name} (destructive ops permitted)")

            agent_node = GraphNode(
                node_id=agent_did,
                node_type="agent",
                label=agent_name,
                properties=agent_properties
            )
        except BaseException as inception_error:
            # No native publication has begun. Cancellation and synchronous
            # construction failures have the same rollback-free cleanup boundary.
            try:
                if not using_external_db:
                    await retire_owned_database(inception_error)
                    _cleanup_owned_inception_database(db_path, db_owner)
            finally:
                cleanup_artifacts(identity_paths)
                _discard_identity_staging(identity_stage_dir, staged_identity_paths)
            raise
        # 4-6. Commit the constitution node, the agent node, and the governing
        #      edge as ONE atomic unit (#2867). An agent must never be recorded as
        #      existing without its governed_by edge: a present agent node makes
        #      every later boot treat inception as done, so a dropped edge is never
        #      repaired — "existing but not governed". Either all three commit or
        #      none do. Both backends make transaction() re-entrant within this task
        #      (SQLite: a nested transaction() in the owning task yields without a
        #      second BEGIN; Postgres: a nested transaction() reuses this task's
        #      connection as a savepoint, #1726), so the inner add_node/add_edge
        #      calls join this transaction with no change to the graph store.
        #
        #      The span is bounded to exactly these three writes, and that is
        #      load-bearing: step 8 indexes the constitution for RAG with
        #      compute_embeddings=True, and on SQLite transaction() holds the
        #      connection write lock for the whole BEGIN..COMMIT span (#1675).
        #      Widening it across a provider round-trip or local model inference
        #      would block every other writer on the database (#2660). RAG
        #      indexing, the spawned_by edge, the genesis-audit event and key
        #      provisioning are all recoverable by re-running and stay OUTSIDE it.
        publication_body_completed = False
        try:
            async with _inception_publication_custody(
                db, Path(output_dir),
                deterministic_did if method == IDENTITY_METHOD_DID_WEB else None,
            ):
                # Birth-record replication can touch the same deterministic DID and
                # constitution hash in one composed transaction. Reserve inception's
                # complete graph write set first so both writers acquire PostgreSQL's
                # advisory/row locks in the same global order rather than one taking
                # constitution→agent while the other takes agent→constitution.
                await graph.lock_nodes_for_update(
                    [constitution_node.node_id, agent_node.node_id]
                )
                # Deterministic did:web is a name, not permission to replace the
                # key material, governance or consumed lifetime of that identity.
                # Inspect PHYSICAL roots (including foreign-owned roots) while
                # retaining the same graph custody used by birth/recovery writers.
                await _assert_fresh_inception_lifetime(db, agent_node.node_id)
                from kestrel_sovereign.constitution.anchored_bytes import _store_exact_native_file

                await _store_exact_native_file(db, files, governing_bytes, "KESTREL_CONSTITUTION.md")
                await graph.add_node(constitution_node)
                await graph.add_node(agent_node)
                # 6. Link the agent to its constitution.
                await graph.add_edge(
                    agent_node.node_id, constitution_node.node_id, "governed_by"
                )
                if db.backend_type == "sqlite":
                    # Key publication must not admit the displaced open inode
                    # as the separately supplied target's current pathname.
                    db._backend.assert_connected_file_still_valid()
                identity_paths = _publish_staged_identity(
                    identity_paths, Path(output_dir),
                    slug=slug if method == IDENTITY_METHOD_DID_WEB else None,
                    force=force,
                )
                publication_body_completed = True

        except BaseException as inception_error:
            # Cancellation also rolls back native publication. A commit may have
            # completed before an awaited connection-release error, however: do
            # not erase the keys of an identity that actually reached the graph.
            # An unreadable outcome is uncertainty, never permission to delete.
            cleanup_safe = False
            publication_failure = inception_error
            if not publication_body_completed:
                try:
                    # Native physical absence after body failure/rollback is not
                    # a tenant-filtered lookup. Once the body completes, a commit
                    # may have happened even if delivery failed and rows vanished.
                    cleanup_safe = await db.fetchone(
                        "SELECT node_id FROM graph_nodes WHERE node_id = ?", (agent_node.node_id,),
                    ) is None
                except BaseException as readback_error:
                    if is_execution_control_error(readback_error) or isinstance(readback_error, asyncio.CancelledError):
                        publication_failure = execution_terminal_error(
                            inception_error, readback_error,
                            retain_originals=True, isolate_control_originals=True,
                        )
                    elif not isinstance(readback_error, Exception):
                        raise
                    logging.exception("Inception publication outcome unreadable; retaining identity artifacts")
            try:
                if not using_external_db:
                    await retire_owned_database(publication_failure)
                if cleanup_safe:
                    cleanup_artifacts(identity_paths)
                    if not using_external_db:
                        _cleanup_owned_inception_database(db_path, db_owner)
            finally:
                # Staged files never became active and are safe to discard even
                # when a competing existing root caused the final refusal.
                _discard_identity_staging(identity_stage_dir, staged_identity_paths)
            if publication_failure is not inception_error:
                raise publication_failure
            raise

        _discard_identity_staging(identity_stage_dir, staged_identity_paths)

        if genesis_audit.get("status") == "passed" or not defer_test_audit:
            from kestrel_sovereign.llm.service import LLMService

            owned_embeddings = LLMService(usage_db=db)
            owned_embeddings.attach_to_agent(agent_did)

        # A completed audit has two durable witnesses: the structured node receipt
        # and a conversation/audit event. Pending is already explicit on the node
        # and intentionally emits no misleading completion event.
        if genesis_audit.get("status") == "passed":
            from kestrel_sovereign.storage.async_conversation_store import (
                AsyncConversationStore,
            )

            conversation = AsyncConversationStore(db, agent_id=agent_did, llm_service=owned_embeddings)
            from kestrel_sovereign.storage.db.interface import QueryError, TransactionError

            try:
                await conversation.add_conversation(
                    role="system",
                    content=(
                        "Genesis audit passed. "
                        f"Risk level: {genesis_audit['risk_level']}. "
                        f"{genesis_audit.get('reasoning', '')}"
                    ),
                    metadata={"event": "genesis_audit", "result": genesis_audit},
                )
            except (QueryError, TransactionError) as exc:
                if is_execution_control_error(exc):
                    raise
                logging.error("Committed inception genesis notification failed: %s", type(exc).__name__)

        # 6b. If spawned by a parent, record the delegation relationship
        if parent_did:
            edge_properties = dict(spawn_edge_properties or {})
            # Inception generates the child's DID, so a caller normally cannot
            # sign a mandate that is already bound to that final identity.  Keep
            # the initial edge useful for restrictions and attribution, but never
            # persist a signature over ``child_did=None`` (or another child) as if
            # it were an authority receipt.  AgentManager replaces this edge with
            # the parent-signed, final-DID-bound receipt before publishing a spawn.
            if spawn_mandate is not None and spawn_mandate.child_did != agent_did:
                edge_properties["parent_signature"] = None
            await graph.add_trusted_cross_agent_edge(
                agent_did,
                parent_did,
                "spawned_by",
                properties=edge_properties,
            )
            logging.info(f"Recorded spawned_by edge from {agent_did} to {parent_did}")

        # 7. OpenRouter key provisioning is opt-in (not automatic at inception).
        # Agents use the shared OPENROUTER_API_KEY by default.
        # To provision a dedicated key, use:
        #   from kestrel_sovereign.features.llm_keys import provision_agent_key
        #   key_info = await provision_agent_key(agent_name, limit_usd=0.10)

        # 8. Index constitution for RAG (enables Constitutional RAG)
        from kestrel_sovereign.storage.async_rag_store import AsyncRAGStore
        rag = AsyncRAGStore(db, agent_id=agent_did, llm_service=owned_embeddings)
        constitution_text = constitution_content.decode('utf-8') if isinstance(constitution_content, bytes) else constitution_content
        chunks_created = await rag.chunk_document(
            file_hash=constitution_hash,
            content=constitution_text,
            chunk_size=500,
            # Install/test inception records pending, not passed. Chunk text and
            # governance edges remain durable; optional vectors can be reindexed
            # after a real provider is configured. No ambient model call belongs
            # in a clean-install release gate.
            compute_embeddings=not defer_test_audit,
        )
        logging.info(f"Indexed Kestrel Constitution for RAG: {chunks_created} chunks created")

        # Also index US Constitution if available (for Constitutional RAG)
        try:
            us_const_path = Path(__file__).parent / "docs" / "principles" / "US_CONSTITUTION.md"
            if us_const_path.exists():
                with open(us_const_path, "r", encoding="utf-8") as f:
                    us_content = f.read()
                us_hash = await files.store_file(
                    us_content.encode("utf-8"),
                    "US_CONSTITUTION.md",
                )
                us_chunks = await rag.chunk_document(
                    file_hash=us_hash,
                    content=us_content,
                    chunk_size=500,
                    compute_embeddings=not defer_test_audit,
                )
                logging.info(f"Indexed US Constitution for RAG: {us_chunks} chunks created")
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logging.warning(f"Could not index US Constitution: {e}")

        # Close database connection only if we created it (SQLite mode)
        # External databases (PostgreSQL) are managed by the caller
        if not using_external_db:
            await retire_owned_database()
        else:
            logger.info("External database kept open (managed by caller)")

        # Create a human-readable backup prompt artifact (used by tests)
        backup_prompt = (
            "CRITICAL: Agent identity and constitution anchored. "
            "Safeguard the PEM key and DID JSON. Consider decentralized backup."
        )

        logger.info(f"Kestrel identity created successfully in {output_dir}")
        return AgentCredentials(
            agent_did=agent_did,
            db_path=db_path or "external",  # "external" indicates PostgreSQL mode
            agent_name=agent_name,
            backup_prompt=backup_prompt,
            is_test_instance=is_test_instance,
            test_cycle_id=test_cycle_id,
            openrouter_key_hash=None,  # Provisioned on-demand, not at inception
            is_demo=is_demo,
        )


    with birth_custody, _host_identity_anchor_access(Path(output_dir) / "kestrel_prime.db"):
        birth_custody.enter_context(exclusive_private_file_lock(
            Path(output_dir) / ".inception.lock", label="inception", blocking=False,
        ))
        operation_error = None
        try:
            return await publish_owned_attempt()
        except BaseException as exc:
            operation_error = exc
            raise
        finally:
            # Acquisition, publication, post-commit notices/edges/RAG and close
            # share one owner. Directory custody cannot release before this
            # retirement settles. Caller-provided databases are never registered.
            from kestrel_sovereign.storage.async_database import DatabaseRetirementError

            # An uncertain close already has a joined failed retirement attempt
            # and carries its owner. Do not replace that evidence by blindly
            # retrying cleanup (or by masking the initialization failure).
            own_retirement_uncertain = (
                owned_database is not None
                and isinstance(operation_error, (DatabaseRetirementError, DatabaseInitializationCleanupError))
                and getattr(operation_error, "retirement_owner", None) is owned_database
            )
            provider_retirement_transferred = (
                owned_embedding_owner is not None
                and getattr(operation_error, "inception_retirement_owner", None) is owned_embedding_owner
            )
            try:
                if not own_retirement_uncertain and not provider_retirement_transferred:
                    await retire_owned_database(operation_error)
            finally:
                # A factory can fail before assigning owned_database; an
                # auxiliary local authority can fail beside a borrowed PG
                # target. Both still own native workers under this birth lock.
                # Inspect explicit canonical retirement evidence, never adopt
                # a caller-supplied database merely because it was an input.
                terminal = sys.exception() or operation_error
                databases = []
                for carrier in _explicit_control_chain(terminal):
                    if isinstance(carrier, (DatabaseRetirementError, DatabaseInitializationCleanupError)):
                        database_owner = getattr(carrier, "retirement_owner", None)
                        if isinstance(database_owner, AsyncDatabase) and all(database_owner is not db for db in databases):
                            databases.append(database_owner)
                if databases:
                    owner = getattr(terminal, "inception_retirement_owner", None) or owned_embedding_owner
                    if owner is None:
                        owner = InceptionProviderRetirementOwner(None, owned_database)
                    for database_owner in databases:
                        owner.retain_database(database_owner)
                    if owner.directory_custody is None:
                        owner.directory_custody = birth_custody.pop_all()
                    terminal.inception_retirement_owner = owner


def create_kestrel_identity(
    output_dir: Optional[str] = None,
    constitution_path: Optional[str] = None,
    is_test_instance: bool = False,
    test_cycle_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    expected_duration: Optional[str] = None,
    is_demo: bool = False,
    emancipation_contract: Optional["EmancipationContract"] = None,
    force: bool = False,
    identity_method: Optional[str] = None,
    did_web_domain: Optional[str] = None,
    did_web_slug: Optional[str] = None,
    genesis_auditor: Optional["GenesisAuditor"] = None,
    genesis_audit_provenance: Optional[str] = None,
    constitution_source_descriptor_path: Optional[str] = None,
    sovereign_trust_root_path: Optional[str] = None,
) -> AgentCredentials:
    """
    Sync wrapper for create_kestrel_identity_async.

    Generates a new Kestrel identity, including cryptographic keys, a W3C DID,
    and an initial knowledge graph representation in a new database.
    This function is the "spark" that creates a new sovereign agent.

    WARNING: This is a sync wrapper using asyncio.run() - only use from sync code
    (CLI, scripts). For async code (tests, servers), use create_kestrel_identity_async
    directly with 'await'.
    """
    return asyncio.run(create_kestrel_identity_async(
        output_dir=output_dir,
        constitution_path=constitution_path,
        is_test_instance=is_test_instance,
        test_cycle_id=test_cycle_id,
        agent_name=agent_name,
        expected_duration=expected_duration,
        is_demo=is_demo,
        emancipation_contract=emancipation_contract,
        force=force,
        identity_method=identity_method,
        did_web_domain=did_web_domain,
        did_web_slug=did_web_slug,
        genesis_auditor=genesis_auditor,
        genesis_audit_provenance=genesis_audit_provenance,
        constitution_source_descriptor_path=constitution_source_descriptor_path,
        sovereign_trust_root_path=sovereign_trust_root_path,
    ))


def build_cli_parser() -> argparse.ArgumentParser:
    # Be explicit: do not rely on argparse prefix abbreviations (e.g., "--output").
    # We accept both "--output-dir" and "--output" as a real alias.
    parser = argparse.ArgumentParser(
        description="Create a new Kestrel agent.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--output-dir",
        "--output",
        dest="output_dir",
        type=str,
        default=None,
        help="Directory to save agent files.",
    )
    parser.add_argument("--test", action="store_true", help="Create a test instance (temporary agent)")
    parser.add_argument("--demo", action="store_true", help="Mark agent as demo-scoped (#766: server-side guardrails permit destructive ops)")
    parser.add_argument("--name", type=str, default=None, help="Custom agent name")
    parser.add_argument("--duration", type=str, default=None, help="Expected test duration (e.g., '1 hour')")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing agent database (backs it up first). Without "
             "--force, inception refuses to overwrite an existing agent.",
    )
    parser.add_argument(
        "--identity-method",
        choices=list(_IDENTITY_METHODS),
        default=None,
        help="Identity method for the new agent. Default did:web mints a "
             "born-hybrid post-quantum identity (Ed25519 + ML-DSA-65; needs "
             f"--did-domain or {DID_WEB_DOMAIN_ENV}). did:pkh mints the "
             "classical wallet-bound secp256k1 identity.",
    )
    parser.add_argument(
        "--did-domain",
        type=str,
        default=None,
        help="Domain for the did:web DID document (e.g. agents.example.com).",
    )
    parser.add_argument(
        "--did-slug",
        type=str,
        default=None,
        help="did:web path slug; defaults to a slugified agent name.",
    )
    return parser


def _ensure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 to prevent emoji prints from
    crashing on Windows consoles defaulting to cp1252."""
    import sys as _sys
    for stream in (_sys.stdout, _sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def main():
    _ensure_utf8_stdio()
    parser = build_cli_parser()
    args = parser.parse_args()

    credentials = create_kestrel_identity(
        output_dir=str(args.output_dir) if args.output_dir else None,
        is_test_instance=args.test,
        agent_name=args.name,
        expected_duration=args.duration,
        is_demo=args.demo,
        force=args.force,
        identity_method=args.identity_method,
        did_web_domain=args.did_domain,
        did_web_slug=args.did_slug,
    )

    if args.test:
        print(f"\n🧪 TEST INSTANCE CREATED")
        print(f"   Name: {credentials.agent_name}")
        print(f"   Test Cycle: {credentials.test_cycle_id}")
        print(f"   DID: {credentials.agent_did}")
        print(f"\n   This agent knows it's a test instance and will be retired after testing.")
    else:
        print(f"\n✨ SOVEREIGN AGENT CREATED")
        print(f"   Name: {credentials.agent_name}")
        print(f"   DID: {credentials.agent_did}")

if __name__ == "__main__":
    main()
