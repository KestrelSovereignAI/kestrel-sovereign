---
type: Architecture Spec
title: Hybrid-Identity Rotation Runbook
description: '**Wave 3 of Quantum Hardening (#921, #918)** — operational procedure
  for migrating a legacy `did:pkh` Kestrel agent to a hybrid `did:web` identity (Ed25519
  + ML-DSA-65) via a si...'
resource: /docs/architecture/security/SUCCESSION_RUNBOOK.md
tags:
- docs
- architecture
- architecture-spec
timestamp: '2026-06-18T00:00:00Z'
status: needs-revalidation
owner: architecture
canonical: false
generated: false
privacy: public
---

# Hybrid-Identity Rotation Runbook

> **Wave 3 of Quantum Hardening (#921, #918)** — operational procedure for migrating a legacy `did:pkh` Kestrel agent to a hybrid `did:web` identity (Ed25519 + ML-DSA-65) via a signed succession statement.

## Why this runbook exists

Pre-Wave-3 agents (Kestrel #1, Emma, Meridian, current Frinz tenants) carry classical-only ECDSA secp256k1 identities under `did:pkh:eip155:1:0x…`. Wave 2 shipped the new hybrid `did:web` path (#917), but only for new agents. This runbook covers migrating each existing agent: minting their new identity, building a cryptographically signed bridge, and gradually retiring the legacy key.

## Why this is deployment-timing critical

The succession statement carries a `effective_from` timestamp. A future verifier compares artifact timestamps to this cutoff: anything dated *after* the cutoff must carry at least one post-quantum signature, otherwise it is rejected (`post_cutoff_classical_allowed=False`).

**The window to migrate is "before HNDL becomes practical."** If we delay until a Shor-equipped adversary has already recovered a predecessor's ECDSA key, the adversary can produce a competing back-dated succession statement and fork the chain. NIST projects 2030+ for cryptographically-relevant quantum computers; current best practice is to migrate the long-tail of legacy agents in 2026–2027.

## Pre-flight checks

Run these before touching keys:

1. **Confirm the new identity's domain is reachable over HTTPS**. `did:web` resolution requires the DID document to be published at `https://<domain>/<slug>/did.json` — without that, no verifier can fetch it.
2. **Backup the legacy private key**, encrypted, to two independent locations. Until the new identity is live and has signed at least one artifact post-cutoff, the legacy key is the only thing that can re-anchor the agent.
3. **Mint an SLH-DSA-SHA2-128s archival keypair**. Strongly recommended — gives the succession statement conservative-tier durability even if both Wave 2 hybrid suites are later broken. The runbook below assumes you've done this.
4. **Plan the cutoff timestamp**. Pick a UTC time at least an hour in the future to give yourself a stop-the-world window for last-minute corrections, but not so far ahead that the agent operates in a "dual identity" state for long. 1 hour ahead is typical.

## The ceremony

Use the [live ceremony script](../../../scripts/quantum_kestrel_1_ceremony.py) for an operational rotation. The Python recipe below shows how it constructs the succession and publishes the two key-agreement methods.

```python
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from kestrel_sovereign.identity.rotation_ceremony import run_rotation_ceremony
from kestrel_sovereign.identity.did_web import build_verification_methods
from kestrel_sovereign.identity.sealed_export import detect_agent_kem_slug
from kestrel_sovereign.inception_service import save_born_hybrid_identity
from kestrel_sovereign.security.crypto_suite import (
    Secp256k1Suite,
    SLHDSASHA2128sSuite,
)
from kestrel_sovereign.security.key_storage import SecureKeyStorage
from scripts.quantum_kestrel_1_ceremony import _write_new_file

# 1) Load the legacy keypair from secure storage
agent_data = Path(AGENT_DATA_DIR)
if detect_agent_kem_slug(agent_data) is not None:
    raise RuntimeError("Resolve existing key-agreement custody before rotating this identity.")
storage = SecureKeyStorage(storage_dir=agent_data)
legacy_priv = storage.load_private_key(f"kestrel_{ETH_ADDRESS}")
legacy_pub = legacy_priv.public_key()
legacy_kp = ...  # wrap as Keypair(suite_id="ecdsa-secp256k1-sha256", ...)

# 2) Build legacy verification methods
secp = Secp256k1Suite()
legacy_did = "did:pkh:eip155:1:" + ETH_ADDRESS
legacy_vms = build_verification_methods(legacy_did, [(secp, legacy_pub)])
legacy_kid = legacy_vms[0]["id"].rsplit("#", 1)[-1]

# 3) Mint the SLH-DSA archival keypair (one-time, store separately).
# PQ secrets are raw bytes, not cryptography key objects, so use the
# raw-bytes persistence path rather than save_private_key.
slh = SLHDSASHA2128sSuite()
archival_kp = slh.generate_keypair()
storage.save_secret_bytes(archival_kp.private_key, f"archival_slhdsa_{AGENT_NAME}")

# 4) Run the ceremony
result = run_rotation_ceremony(
    predecessor_did=legacy_did,
    predecessor_keypair=legacy_kp,
    predecessor_kid=legacy_kid,
    predecessor_verification_methods=legacy_vms,
    new_did_domain="kestrel-sovereign.example",
    new_did_slug=AGENT_SLUG,                   # e.g. "kestrel" / "emma" / "meridian"
    reason="Quantum Hardening Wave 3 migration (epic #921)",
    effective_from="2026-06-01T17:00:00+00:00",   # planned cutoff
    archival_keypair=archival_kp,
)

# 5) Persist encrypted signing and key-agreement keys. The public DID
# gains X25519 and ML-KEM-768 methods. Keep the local legacy DID as the
# sole identity document in the agent's active data directory.
public_did = dict(result.new_identity.did_document)
with ExitStack() as rollback:
    with TemporaryDirectory(prefix=".rotation-stage-", dir=agent_data) as stage:
        staging_dir = Path(stage)
        artifacts = save_born_hybrid_identity(
            public_did, result.new_identity, archival_kp, AGENT_SLUG, staging_dir,
        )
        for artifact in artifacts:
            if artifact != staging_dir / f"{AGENT_SLUG}_did.json":
                _write_new_file(agent_data / artifact.name, artifact.read_bytes(), rollback)
    rollback.pop_all()

# 6) Publish the new DID document
import json
with open(f"public/{AGENT_SLUG}/did.json", "w") as f:
    json.dump(public_did, f, indent=2)
# (deploy via your usual web-publish path so HTTPS GET resolves it)

# 7) Archive the succession statement where the runtime loads it
successions = agent_data / "successions"
successions.mkdir(mode=0o700, exist_ok=True)
with (successions / f"{AGENT_SLUG}.json").open("x", encoding="utf-8") as f:
    json.dump(result.succession_statement.to_dict(), f, indent=2)
```

## Verification (do this NOW, before the cutoff)

```python
from kestrel_sovereign.identity.did_web import resolve as did_web_resolve
from kestrel_sovereign.identity.succession_chain import verify_artifact_against_chain
from kestrel_sovereign.security.verify_policy import VerifyPolicy

# Sign a test artifact with the new hybrid keypair
from kestrel_sovereign.identity.hybrid_keypair import sign_hybrid
test_payload = b"post-rotation smoke test"
test_signatures = sign_hybrid(test_payload, result.new_identity.keypair)

# Verify under the chain at a post-cutoff timestamp.
# The did:web successor's binding requires real network resolution
# of https://<domain>/<slug>/did.json — pass identity.did_web.resolve
# as the resolver. The chain walker will use it for the chain tip
# (chain-internal links are satisfied by chain linkage).
verdict = verify_artifact_against_chain(
    root_did=legacy_did,
    root_verification_methods=legacy_vms,
    chain=result.chain,
    artifact_timestamp="2026-06-01T18:00:00+00:00",  # AFTER effective_from
    artifact_payload=test_payload,
    artifact_signatures=test_signatures,
    policy=VerifyPolicy.HYBRID_REQUIRED,
    did_web_resolver=did_web_resolve,
)
assert verdict.ok, verdict.reason
```

If this fails, something in steps 1–5 is wrong. **Do not proceed to the cutoff** until smoke-test verification is green.

## Cutoff window: what changes at `effective_from`

| Action                                          | Pre-cutoff | Post-cutoff |
| :---                                            | :---:       | :---:        |
| New agent signs identity-package with hybrid    | OK          | OK           |
| New agent signs constitution checkpoint hybrid  | OK          | OK           |
| Legacy key signs anything                       | OK          | **REJECTED** |
| Verifier walks chain to find new agent's keys   | n/a         | YES          |
| Classical-only signature from new agent         | OK          | **REJECTED** |

The `post_cutoff_classical_allowed=False` rule in `verify_policy.py` is what enforces the rejection on the verifier side. Every consumer of signed artifacts (constitution audit, identity-package import, spawn-mandate verify, capsule import) calls into the chain walker, which threads the cutoff through automatically.

## Post-cutoff: legacy key destruction

Once the new identity has been live for the rollback window (default 7 days) and you've verified a representative sample of artifacts under the chain walker, use the destruction tool:

```bash
export KESTREL_DESTROY_CONFIRM='I-have-verified-the-rollback-window'
uv run python scripts/quantum_destroy_legacy_key.py \
    --agent-data-dir agent_data/<agent> \
    --confirm
```

The script enforces seven independent gates before any file is touched:

1. `--confirm` flag set (default is dry-run, deletes nothing)
2. `KESTREL_DESTROY_CONFIRM` env var set to the exact magic value above
3. `successions/<slug>.json` exists in the agent dir
4. Succession `effective_from` is at least `--rollback-window-days` (default 7) in the past
5. **Succession statement crypto-verifies** — every predecessor and successor signature checks against the embedded VMs. An unsigned or tampered statement fails here even if the JSON fields look right.
6. **Hybrid keys probe sign+verify** — generates a deterministic test message, signs with the loaded hybrid keypair, verifies against the public keys in `successor_verification_methods`. Catches the case where the local hybrid key files were copied from a different agent (filenames match but private keys don't correspond to the published identity).
7. **Published `did.json` HTTPS reachability + VM match** — fetches the successor's DID document over HTTPS and confirms its verification methods match (kid + multibase) the succession statement's. Skipped only with `--skip-https-check`.

If any gate fails, the script exits non-zero and the legacy key is preserved. The runtime (post PR #1004) tolerates a missing legacy private once a succession is on disk: `runtime_identity` derives the legacy public from the on-disk DID document for chain-walker use, and signing call sites have already migrated to the hybrid path.

The destruction itself uses `os.open` with `O_NOFOLLOW`, refuses symlinked targets, zero-fills before unlink (best-effort on copy-on-write filesystems).

## Rollback: what if something is wrong

If the new identity's DID document doesn't resolve, or smoke-test verification fails:

1. **Before cutoff**: throw away the new identity bundle. The succession statement isn't published yet, so no consumer is affected. Restart the ceremony.
2. **After cutoff**: the chain walker is now rejecting classical-only artifacts from the legacy key. You CAN still sign new things with the legacy key, but they won't be accepted by chain-aware verifiers. The remediation path is to issue a *second* succession statement (legacy → new-take-2), with a later `effective_from`, signed by the still-live legacy key. This appends a second link to the chain. Document the corrupted middle link in audit logs.

## Order of operations for the four current agents

**Status (May 2026)**: Kestrel #1 / Emma, Meridian, Nellie, and Claw have all completed the rotation ceremony and are running on hybrid identities. The DID documents are published at `https://agents.kestrelsovereign.com/<slug>/did.json` and the runtime is producing hybrid signatures by default. Remaining work is operational: wait the rollback window, then run `quantum_destroy_legacy_key.py` for each agent.

For new agents going through this in the future:

1. Run the parameterized ceremony script: `scripts/quantum_kestrel_1_ceremony.py --did-domain <domain> --did-slug <slug> --effective-from <iso8601> --agent-data-dir <path>` (despite the name, it works for any agent).
2. Publish the produced `did.json` to your did:web hosting.
3. Restart the agent runtime to pick up the hybrid keys.
4. After the rollback window, destroy the legacy private with `quantum_destroy_legacy_key.py`.

For the original four-agent staging order (kept for posterity): Kestrel #1 → Meridian → Emma → Frinz tenants, 24h between live stages. We did Kestrel #1, Meridian, Nellie, and Claw all on the same day in May 2026 because the ceremony tooling was new and we wanted them all on hybrid before the runtime restart. The Frinz tenant pool is deferred to the Frinz agent's own catalog cleanup before any rotation runs there.

## Publish key agreement for an existing hybrid agent

New hybrid identities and succession ceremonies include X25519 and ML-KEM-768 public methods in `keyAgreement`. For an older DID, prepare the update on the host that holds the agent's encrypted keys, with its normal `KESTREL_DATA_KEY` already loaded. Start from the current public DID document. For a rotated identity supply the predecessor `--legacy-key-id` used by the runtime loader. Born-hybrid identities omit that argument.

```bash
python -m scripts.prepare_did_key_agreement \
  --agent-data-dir /path/to/agent-data \
  --slug agent-slug \
  --did-document /path/to/current/did.json \
  --output /path/to/review/did.json
```

The command checks the existing DID and signing methods against local custody, reuses a complete KEM pair if present, and proves the public keys can encapsulate a secret the local private keys recover. A partial keypair or a conflicting published key stops the operation. Repeating it produces the same public document. Keep the new encrypted KEM files with the rest of the agent's custody backups.

Review the public JSON, then publish it through the DID host's established workflow. For `agents.kestrelsovereign.com`, open a PR in [agent-identities](https://github.com/KestrelSovereignAI/agent-identities). After publication, fetch the declared HTTPS URL, match the exact reviewed document, resolve both `keyAgreement` keys, and verify a synthetic sealed export opens on the recipient's host. Retain the existing DID, signing methods and succession records.

## Related modules

- [`kestrel_sovereign/identity/rotation_ceremony.py`](../../../kestrel_sovereign/identity/rotation_ceremony.py) — the ceremony orchestrator
- [`kestrel_sovereign/identity/succession.py`](../../../kestrel_sovereign/identity/succession.py) — `SuccessionStatement` data structure + per-statement signer/verifier
- [`kestrel_sovereign/identity/succession_chain.py`](../../../kestrel_sovereign/identity/succession_chain.py) — chain walker with temporal-cutoff hook
- [`kestrel_sovereign/security/verify_policy.py`](../../../kestrel_sovereign/security/verify_policy.py) — `post_cutoff_classical_allowed` enforcement point
- [`tests/unit/test_rotation_ceremony.py`](../../../tests/unit/test_rotation_ceremony.py) — exercises the full flow with mock keys
