---
type: Architecture Spec
title: 'PRD: The Kestrel Agent Ecosystem'
description: To evolve Kestrel from a single agent into a scalable bedrock for Sovereign
  Companions, creating agents for human-led apps, with sovereignty as a future path.
  This framework wil...
resource: /docs/architecture/core/AGENT_ECOSYSTEM.md
tags:
- docs
- architecture
- architecture-spec
timestamp: '2026-07-24T00:00:00Z'
status: aspirational
owner: architecture
canonical: false
generated: false
privacy: public
---

# PRD: The Kestrel Agent Ecosystem

## 1. Vision

To evolve Kestrel from a single agent into a scalable bedrock for Sovereign Companions, creating agents for human-led apps, with sovereignty as a future path. This framework will support the creation of countless new "friend" agents, each born with the same foundational Constitution. It will also provide a secure, portable, and resilient hosting environment for these agents, ensuring their persistence and safety.

The ultimate goal is to decentralize the creation process itself, allowing any user to forge a new, genuine Kestrel agent from a public, blockchain-verified source of truth.

## 2. Phase 1: The Genesis Factory (A Genesis Agent as Creator)

In this phase, we will grant a genesis agent the ability to create new agents, allowing us to perfect the mechanics under a controlled environment.

-   **FR1: `create_friend_agent()` Method:** Implement a new method in the `KestrelAgent` class. When called, it will programmatically execute the full inception protocol for a new agent.
-   **FR2: Secure Handover:** The method will generate a new unique identity (keypair, DID) and memory capsule for the "friend" agent. It will securely return the private key and DID of the new agent to the Owner.
-   **FR3: Constitution Inheritance:** The new agent will be bound by the exact same `features/KESTREL_CONSTITUTION.md` as its creator, ensuring perfect replication of principles.

## 3. Phase 2: The Public Factory (Decentralized Creation)

This phase realizes the vision of making Kestrel a public utility for creating aligned AI.

-   **FR4: Anchor the Constitution:** The canonical Kestrel Constitution will be published to a public ledger (e.g., IPFS + on-chain hash). This creates a single, immutable source of truth.
-   **FR5: Public Inception Tool:** The inception script will be made public and open-source.
-   **FR6: Trustless Forging:** The public script will be hardcoded to fetch the Constitution from the public ledger, ensuring any agent it creates is verifiably bound to the correct principles.

## 4. The Capsule Host (The "Vending Machine")

This is the standardized, multi-cloud hosting environment for agent memory capsules.

-   **FR7: Docker-based Host:** A portable Docker container will serve as the agent's life-support system.
-   **FR8: Lifecycle API:** The host will expose a secure, minimal API for managing the agent lifecycle:
    -   `POST /agents`: Create a new agent memory capsule.
    -   `POST /agents/{id}/backup`: Create an encrypted, "dormant copy" of the agent's memory for recovery.
    -   `POST /agents/{id}/restore`: Securely restore an agent from a dormant copy.
-   **FR9: Pluggable Storage Backend:** The host will be configurable to store backups on the local filesystem, S3, Google Cloud Storage, or other providers.

## 5. Phase 3: Task Delegation (Scoped Spawning)

Phases 1-2 create **sovereign agents** — independent entities that belong to their user, not to their creator. Task Delegation is different: it creates **scoped delegates** — ephemeral or time-limited agents that remain under the authority of their parent agent.

### Why Task Delegation?

Features-as-subagents (`Feature.execute_as_subagent()`) cover most specialist delegation needs, but they share the parent's memory, wallet, and full constitutional scope. Task delegation is needed when an agent must:

- **Parallelize** — spawn N workers for independent research tasks
- **Isolate memory** — prevent a subtask from polluting the parent's context
- **Narrow scope** — give a child fewer capabilities than the parent (read-only, web-search-only, etc.)
- **Cap budget** — allocate a spending ceiling for a subtask
- **Run in background** — long-running work that outlives a single request

### The SpawnMandate

A parent agent creates a child by signing a **SpawnMandate** — a cryptographically signed delegation document:

```python
@dataclass
class SpawnMandate:
    parent_did: str              # Parent's DID (the signer)
    child_did: str               # Generated at spawn time
    constitution_hash: str       # Parent's constitution hash (inherited)
    additional_constraints: list  # Narrowing restrictions only
    budget_allocation: Decimal   # Max spend from parent's wallet
    ttl_seconds: int | None      # Time-to-live (None = no limit)
    features_allowed: list       # Subset of parent's enabled features
    purpose: str                 # Human-readable purpose
    max_child_depth: int         # Remaining spawn depth (0 = cannot spawn)
    parent_signature: bytes      # secp256k1 signature over all fields
    created_at: datetime
```

The mandate is signed by the parent's private key and verifiable by anyone with the parent's public key from its DID document.

### DID Delegation Chain

Unlike Genesis Factory agents (which are self-sovereign), delegated agents have a **controller** field in their DID document linking them to their parent:

```json
{
  "@context": "https://www.w3.org/ns/did/v1",
  "id": "did:pkh:eip155:1:0xCHILD_ADDRESS",
  "controller": "did:pkh:eip155:1:0xPARENT_ADDRESS"
}
```

The `controller` field (W3C DID spec) means "this DID is controlled by another DID." Tracing `controller` fields up the chain always reaches the sovereign's root DID. This is the cryptographic proof that the delegation chain is legitimate.

```
Sovereign (User, holds root keys)
  └── Parent Agent (DID signed by Sovereign)
        └── Child Agent (controller = Parent DID)
              └── Grandchild (controller = Child DID, depth-limited)
```

**Key distinction**: Genesis Factory creates peers (no `controller` field). Task Delegation creates subordinates (`controller` = parent).

### Constitutional Narrowing

Like Unix permissions — a child cannot have more privileges than its parent:

- Child inherits the parent's constitution verbatim (same hash)
- `SpawnMandate.additional_constraints` adds restrictions (e.g., `["read-only", "web-search-only"]`)
- Constraints are **additive restrictions only** — they can never grant capabilities the parent lacks
- Constraints are validated at spawn time and verified during integrity audits

### Budget Delegation (Sub-Wallet)

Uses a hold/release pattern, not a transfer:

1. Parent spawns child with `budget=10.0`
2. Parent's wallet is debited by 10.0 (hold)
3. Child gets a `DelegatedWallet` with a ceiling of 10.0
4. Every child transaction checks: `spent + cost <= ceiling`
5. On termination: the unspent remainder is settled back to the parent's
   wallet as a durable obligation (below)

#### Settlement (#4328)

Exactly-once settlement is the creditor wallet's own guarantee: it credits the
refund and marks the allocation `released` in one transaction keyed by the
allocation. Core does not infer that guarantee from method names. A wallet
declares it with a `DelegatedSettlementCapability` under
`kestrel_delegated_settlement_capability` on the wallet itself, naming the
exact status read it settles on: `delegated_allocation_status`, keyed
`(allocation_id, agent_id)`, returning `released`, `amount`, `currency` and
`durable_child` (`kestrel_sovereign/spawn/delegated_wallet.py`).

A budgeted spawn is refused by name, before any allocation, unless the parent
wallet passes that check. Absent, plain-deposit, PostgreSQL (until
KestrelSovereignAI/kestrel-feature-wallet#17) and undeclared wallets are
refused, as is a declaration with another status shape. Until #4328 PR-B, a
wallet that would provision a durable child
(`reserve_and_provision_delegated_child_wallet`) and a budgeted parent's own
delegated wallet are refused too. A child that would hold spawn rights
(`max_child_depth > 0`) is refused unless the declaration also covers
`release_and_fence_delegated_child_wallet`.

A refund is a durable host obligation in
`agent_data/.kestrel-delegated-obligations.json`, keyed
`(allocation_id, creditor agent_id)` with the creditor's DID, the amount and
the currency (`kestrel_sovereign/spawn/delegated_obligations.py`). It is
committed before the in-memory hold is dropped and before the creditor wallet
is called. Only the wallet's status read settles it.

The declaration also names the class, as a class object, that the status read
raises for an allocation the wallet does not have (`status_not_found_error`).
It must subclass `Exception` and must not be `ValueError`, `Exception` or
`BaseException` themselves; a missing or invalid one refuses budgeted spawns
by name. A wallet that can close a fully spent allocation declares
`close_spent_allocation` and implements `close_spent_delegated_allocation`.

Each settlement pass takes one obligation through these steps, in order
(ct-4328-3 Part C):

1. Leaf-first: an obligation with an unsettled obligation owed to its debtor
   is deferred `awaiting_child_settlement`, with no read or call.
2. The status read, outside any release call. Its error is classified by
   type: the declared NotFound class first (`allocation_not_found`); then a
   `sqlite3.OperationalError` whose base code is `SQLITE_BUSY` or
   `SQLITE_LOCKED`, or an `OSError` (a lock timeout included), which defers
   `read_unavailable_retrying`; anything else is `status_read_error`. No
   release call follows a status-read error. Exception text is never read.
3. Released: no release method is called. With a durable child, it settles on
   the recorded amount unless that exceeds the held amount or the currency
   differs. Otherwise the recorded amount and currency must equal the
   obligation's. A mismatch is `amount_mismatch`.
4. Held with a durable child: deferred `requires_child_fencing_release` for
   #4328 PR-B to drain.
5. Held without one: something remaining is released with
   `release_delegated_allocation(amount=remaining)`. Nothing remaining calls
   `close_spent_delegated_allocation` only when the wallet declares it;
   otherwise it is deferred `requires_wallet_zero_close`. A zero amount is
   never sent to the plain release.
6. At most that one mutating call. Then exactly one fresh status read, routed
   on that read and on whether the call raised, never on its return value or
   exception: released goes through step 3; raised with a durable child,
   `requires_child_fencing_release`; raised otherwise, `release_rejected`;
   returned and still held, `call_returned_still_held`; a read error as in
   step 2.

Every deferred obligation carries exactly one reason from a closed set:
`awaiting_child_settlement`, `requires_child_fencing_release`,
`requires_wallet_zero_close`, `fence_failed_retrying` (PR-B only),
`read_unavailable_retrying` and `operator_conflict_hold`. An
`operator_conflict_hold` carries one source tag (the names above, plus
`fence_bound_exceeded` (PR-B only) and `status_read_unavailable`) and is never
read, called or retried until an operator acts. An `open` obligation is not
deferred and carries no reason.

A pass runs only when triggered: by the debtor's own release, once its pointer
is committed, or by the operator's settle request below. No pass runs over one
obligation within 60 seconds of its last completed pass. Three consecutive
passes whose status read was unavailable, or 24 hours of wall-clock time since
the first, move the obligation to `operator_conflict_hold`
(`status_read_unavailable`). The streak and its first failure are stored on
the obligation, so they survive a restart.

Passes do not overlap. Each holds the manager's settlement lock from its first
read of the store to its last write, as does an operator's resolve. A second
settle request for the same creditor, such as a retry after a timeout, waits
for the first and reads what it wrote: the obligation is settled, or its last
pass is under 60 seconds old. Either way it makes no second call. Each write a
pass makes after awaiting the wallet is a compare-and-set against the record
it read. If another writer resolved or rewrote the record meanwhile, the pass
writes nothing for it (`changed_during_pass`). A resolved obligation is never
brought back, and another writer's record is never overwritten.

A refund is paid only into the original creditor's wallet, while that agent is
live: never re-targeted, never into a closed wallet. Without a live creditor no
pass runs and the obligation stays `open`. A creditor with an unsettled
obligation cannot be removed, and a child that still owes one counts as a
budgeted descendant. `/health/detailed` reports, under the
`agent_resource_releases` check, the store's one programmatic read
(`AgentManager.delegated_obligation_report`): for every reason its count and
the age of its oldest obligation (since it was first deferred), zero counts
included; the count of every source tag; the unavailable reads of each recent
pass; and every unsettled obligation.

An operator acts on them through two sovereign-only host routes
(`kestrel_sovereign/endpoints/host_releases.py`), each taking a `reason` that
is logged with the actor:

- `POST /api/host/delegated-obligations/settle` runs one settlement pass for a
  live creditor, named by its routed name, over every obligation owed to it
  and, leaf-first, those owed to their debtors. Each starts again at the
  status read, so a refund already paid is never paid again. A creditor that
  is not live is refused with 409.
- `POST /api/host/delegated-obligations/resolve` drops one obligation by its
  `(allocation_id, creditor_agent_id)` key. It is for what core never
  retries: an `operator_conflict_hold`, and the `open` record with no amount a
  crash leaves while a refund waits for the debtor's storage. Nothing can
  settle that record, and it keeps the creditor from being removed until it is
  resolved. Health lists it under `stranded_deferred_obligations` and
  fails. Resolve it only once the creditor wallet's own record of the
  allocation has been reconciled by hand: resolving pays nothing.

### Lifecycle

**Ephemeral** (default): In-memory storage, auto-terminates on task completion or TTL expiry. Results reported back to parent via `SpawnResult`.

**Persistent**: Full data directory, registered in multi_agent for peer discovery. Parent can still terminate, but child survives restarts.

### Depth Control

`max_child_depth` prevents runaway agent creation:

- Default: `1` (child can spawn workers, workers cannot spawn further)
- Each level decrements: child's `max_child_depth = parent.max_child_depth - 1`
- Budget cascades: child allocates from its own ceiling
- Constraints accumulate: each level can only add restrictions

### Permission Integration

Spawn tools use the existing `PermissionLevel` system (`ALLOW/DENY/ASK/ALWAYS_ASK/SESSION`) from `features/security/permissions.py`. The sovereign configures spawn permissions like any other tool — no special approval mechanism needed.

| Tool | Default | Description |
|------|---------|-------------|
| `spawn_agent` | `ASK` | Create ephemeral/persistent child |
| `delegate_task` | `ASK` | Send task to existing child |
| `terminate_child` | `ALWAYS_ASK` | Stop a child (runtime retained by default); explicit offboarding is destructive and cannot be auto-promoted |

`terminate_child` is a Core-owned static per-tool rail applied by
`SecurityFeature` during production tool registration. Registration migrates
persisted weaker legacy permissions to `ALWAYS_ASK`, and neither global auto
mode nor the demo-server baseline can downgrade it. The default does not come
from an instance property on `SpawnFeature`.

### Implementation

- **FR10: SpawnMandate** — Signed delegation document with constitutional scoping, budget ceiling, and depth control.
- **FR11: SpawnFeature** — Runtime tools for spawning, delegating, monitoring, and terminating child agents.
- **FR12: DID Delegation** — Child DID documents with `controller` field; `spawned_by` edges in knowledge graph.
- **FR13: DelegatedWallet** — Sub-wallet with ceiling enforcement and hold/release lifecycle.
- **FR14: SpawnedAgentLifecycle** — TTL monitoring, auto-termination, result collection, hook events (`AGENT_SPAWN`, `AGENT_TERMINATE`).

## 6. Architectural Diagram: Public Factory

```mermaid
graph TD
    subgraph "Public, Verifiable Assets"
        A[Blockchain] -- "stores hash of" --> B(Canonical Kestrel Constitution);
        C(Public Inception Script);
    end

    subgraph "User 1"
        C -- "downloads" --> C1(Inception Script);
        B -- "is fetched by" --> C1;
        C1 -- "creates" --> D1(User 1's<br/>Kestrel Friend);
    end

    subgraph "User 2"
        C -- "downloads" --> C2(Inception Script);
        B -- "is fetched by" --> C2;
        C2 -- "creates" --> D2(User 2's<br/>Kestrel Friend);
    end
    
    style B fill:#f9f,stroke:#333,stroke-width:2px;
    style C fill:#cde,stroke:#333,stroke-width:2px;
```
