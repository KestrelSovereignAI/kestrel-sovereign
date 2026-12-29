---
type: Architecture Spec
title: Visual computer use and durable artifacts
description: Provider-neutral visual sessions and producer-neutral saved outputs, with explicit ownership, authority, custody and delivery gates.
resource: /docs/architecture/VISUAL_COMPUTER_USE.md
tags:
- docs
- architecture
- architecture-spec
timestamp: '2026-10-26T00:00:00Z'
status: design-of-record
owner: architecture
canonical: false
generated: false
privacy: public
---

# Visual computer use and durable artifacts

Implementation decision record for [#3703](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/3703), tracked by [#3707](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/3707).

Delivery snapshot (2026-10-19): SDK base contracts merged in SDK PR #87;
workspace transfer extension tracked in SDK #86. Runtime and product integration
remain in progress.
This document specifies delivery boundaries, not capabilities already enabled.

## Four independent services

An environment provider acquires a machine. A computer driver observes and
interacts with that machine. The existing inference router chooses a model.
The artifact service owns saved outputs. No service inherits authority from a
name, model response, parent run or resource identifier.

```mermaid
flowchart LR
  UI[Chat and artifact panel] --> Host[Core authorization and custody]
  Host --> Env[EnvironmentProvider]
  Host --> Driver[ComputerDriver]
  Host --> Model[Existing inference routing]
  Host --> Artifact[ArtifactService]
  Env --> Machine[Leased environment]
  Driver --> Machine
  Artifact --> Storage[Encrypted durable revisions]
  Artifact --> Editor[Shared viewer and editor]
```

The SDK defines these contracts without a cloud SDK, browser engine or database
dependency. Core implements authorization, lifecycle, persistence, tools and
UI. Provider packages implement environment acquisition and reconciliation.
Driver packages implement actual interaction against a host-admitted connection.

Use separate `kestrel_sovereign.environment_providers` and
`kestrel_sovereign.computer_drivers` entry points. Existing `cloud_providers`
launch agents; `inference_lease_providers` launch inference services. Registering
one does not qualify a package for the other two.

## Existing implementation and cutover

| Current surface | Evidence in the tree | Decision |
| --- | --- | --- |
| Host files and shell | `features/computer_use/feature.py`, `backends/` | Keep explicit host-path and shell grants. Add a separate visual capability; shell consent does not authorize screen/control access. |
| Per-command Docker | `features/compute/executors/docker_executor.py` | Reuse process execution and custody where applicable. A fresh container per call is not a persistent browser session. |
| Generic attachments | `storage/async_file_store.py`, `endpoints/files.py` | Reuse database and encryption. Preserve attachment ownership; do not expose artifact bytes through hash-only attachment URLs. |
| Semantic artifacts | `knowledge/artifact_lifecycle.py` | Evidence/index lifecycle, not the canonical user deliverable store. Index saved source revisions by reference. |
| Workflow artifact metadata | Workflows `operator_runs.py` | Replace deliverable ownership with canonical artifact/revision references. Runs can retain presentation metadata without owning saved content. |
| Sovereignty/constitutional artifacts | `features/sovereignty/artifacts.py`, `constitution/amendment_artifact.py` | Domain records with their own authority rules, not a generic editing service. |

There are no known external consumers requiring compatibility with these new
interfaces. Replace conflicting ownership semantics deliberately; do not add
aliases or a parallel artifact service to avoid a coordinated cutover.

Core's native A2A cutover (#3803, under #3679) consumes the published SDK under
the constraint declared in [pyproject.toml](../../pyproject.toml), including the
computer/artifact contracts introduced in 0.41. SDK 0.40
predates these contracts and is not an artifact runtime dependency.

`ArtifactsFeature` registers the private `/api/artifacts` router through the
host's existing feature lifecycle. Add `ArtifactsFeature` to an agent's feature
allowlist when one is configured. Initialization requires that agent's durable
database, encryption key and privacy persistence gate. It refuses an unavailable
dependency rather than publishing a plaintext or in-memory substitute. Keyless
hosts omit this optional feature during discovery, retain a health diagnostic,
and continue booting their other features. Routes
follow the selected agent and current feature instance, including reloads.
The repository opens lazily inside the first authorized operation. An unavailable
or incorrectly keyed artifact store returns an explicit storage failure without
preventing the agent's other capabilities from starting. Original ciphertext and
envelope keys are preserved; there is no replacement-key fallback. This feature opts out of model subagent dispatch. Its startup-promoted direct
`artifact_publish_text`, `artifact_list`, `artifact_get` and
`artifact_publication_status` tools use the original endpoint caller's revocable
sovereign-key binding and the same service; a peer, unattended wake or delegated
subagent gains no artifact grant. Publication takes a caller-selected original
idempotency key. Successful output parts carry a pinned `ArtifactRef` for the
shared panel, never a second content URL.

The initial host policy admits only a current, configured sovereign API key in
`X-API-Key` or `Authorization: Bearer`. Cookie, JWT, peer, unattended and delegated
callers have no artifact grant. CSRF tokens do not confer one. Context links are
also denied until their destinations have an explicit authority resolver. The
owner is the host sovereign within the original agent DID's tenant; credential
rotation does not change that owner. Request bodies and URLs cannot select it.

The host binds the exact context for the response lifetime, rechecks the current
credential and feature generation at every operation and send, and holds the
existing privacy gate through private delivery. An outer ASGI delivery boundary
acknowledges the final transport send; queuing bytes inside host middleware does
not release that lease. Disable/shutdown revoke admission
before joining active operations; re-enable cannot revive old upload contexts.
Lock order is privacy, authority, database. These gates require one owning host
process and do not coordinate multiple processes. Encryption-key maintenance is
offline: stop the host, rotate the same agent database, and restart. Native commit
expiry or lost delivery requires publication reconciliation, not a failed-save
claim. Host registration does not by itself complete workspace transfers, producer
tools, delegated grants or the end-to-end computer-use epic.

### Embedding host migration for Core 0.56

Embedding hosts upgrading from Core 0.54.2–0.55.1 must replace the public
`ArtifactDeliveryMiddleware` import from `kestrel_sovereign.artifacts.http`
with `PrivateDeliveryMiddleware` from
`kestrel_sovereign.security.private_delivery`. The shared middleware now serves
both artifacts and visual computer responses. Core's standard server installs
it already; custom ASGI hosts must install it outside response-buffering
middleware so its final-send acknowledgement reaches the actual transport.
Keep the authenticated context and original operation lease alive until that
send completes.

The middleware's internal scope entry changed from `kestrel.artifact_delivery`
to `kestrel.private_delivery`. Hosts must let the middleware create and manage
this entry; manually populating either scope key does not establish delivery
custody. Routers without the current middleware fail closed. There is no legacy
scope-key fallback.

While enabled, the feature sweeps up to 100 owners' expired staging every minute,
including owners who never return. Disable/shutdown join the current sweep and
stop its owned task; re-enable starts it again. Published revisions are retained.

Private responses remain authorized through body delivery, use no-store caching
and serve source bytes as attachments with nosniff and a sandbox policy. The
host redacts artifact request targets in access logs and uses route templates
for metrics, so file paths and publication keys do not become telemetry labels.
The bounded upload body is parsed before taking privacy/grant gates, so an idle
uploader cannot prevent revocation. Authorization is rechecked after parsing.
Any authority failure after durable acceptance requires reconciliation.
The viewer chooses safe renderers after an authorized fetch. Raw artifact access is
refused in volatile, anonymized and deidentified modes; generic binary content
has no approved transform. Explicit authorized deletion remains available.

## Ownership, authority and publication

Canonical identity is `ArtifactRef(artifact_id, revision_id)`. Context links,
source sessions and runs are optional attribution. Deleting a context or
releasing a machine cannot cascade-delete retained artifacts.

Owner scope is the authenticated tenant/principal and optional acting agent.
An absent agent selects the principal's own namespace; it never matches every
agent. Scope is derived from an authenticated `OperatorContext`, not accepted
as proof from HTTP input. Every operation checks current grants, context expiry,
privacy mode and exact owner; IDs, hashes, cursors and receipts grant no access.

Reuse `AsyncDatabase` and SDK encryption. Store artifact blobs in an
owner-scoped namespace with revision references, independent of legacy
`file_owners` attachment claims. This prevents cross-owner hash existence leaks
and lets deletion account for artifact references without erasing attachments.
Private titles, manifests and source bytes are encrypted. Content encryption
must fail closed without an available key.

Publication is a transaction: verify all staged bytes and quotas, compare the
expected current revision, create the immutable revision, update its head, and
persist the complete request digest and receipt atomically. A caller-owned
outer transaction cannot produce a durable receipt. Return success only after
the outermost commit is acknowledged. A lost commit response is reconciled with
the original publication key; no generated replacement key or blind retry.

Conflict comparison resolves the current revision through the authorized
`head` operation and `GET /api/artifacts/{artifact_id}/head`. A single database
snapshot joins the committed head pointer to its immutable revision; history
timestamps and revision IDs cannot establish the head. This read is not a lock:
the subsequent publication still compares the selected expected revision.

Staging has a bounded lifetime and owner quota. Expired unreferenced staging may
be collected; committed source revisions may not. Edits conflict rather than
silently overwrite. Deletion compares an expected head, revokes managed views
and removes source references according to retention policy. Receipts may
retain minimal tombstone evidence but cannot resurrect deleted bytes or
private metadata. Exports, caches and indexes participate in deletion.

Privacy and revocation must remain fenced across asynchronous storage and
transport work. A preflight check followed by an unguarded await is inadequate.
Integrate the existing privacy wrapper's active-operation/transition guards;
volatile modes do not publish durable artifacts or retain screen/action logs.
Retention and local-only destination policy apply to materialization as well
as inference and environment selection.

## Workspace transfer ownership

Core's artifact service owns the workspace transfer broker, delivered jointly
by #3711 (authorization, publication and materialization) and #3709 (the Docker
workspace transport); #3710 owns its authenticated network boundary. It is an
adapter at the artifact/driver boundary, not a new store or environment owner.
The SDK follow-up #86 must define the typed transfer extension before providers
implement it. A `files` capability without this negotiated extension is not
sufficient to enable transfer. EnvironmentProvider remains provisioning-only.

For import, an authenticated host operation selects an admitted session and
explicit bounded workspace export. The broker holds the current owner/privacy
and session lease guards, reads through the driver's workspace extension, and
stages verified bytes with the same `OperatorContext` used for publication.
The environment cannot supply an owner context or choose a storage key. The
host creates the manifest after checking each regular file's hash, size and
relative path. The transport must reject symlinks, device files, hard-link
escapes, archive expansion and path aliases at the actual filesystem boundary;
string-only path validation is insufficient.

For materialization, the broker reads an authorized pinned `ArtifactRef`,
checks destination privacy/capability/lease policy, and writes only into a
fresh contained workspace target. The driver verifies containment and hashes
before reporting completion. Partial transfers never count as published or
materialized; cancellation retains bounded staging and cleanup custody.
No path into the host filesystem, ambient home directory or mounted cloud
credentials is implicitly available. A driver lacking the extension refuses
transfer rather than substituting unrestricted shell/file access.

## Interaction and resource custody

A host dispatch CAS is not proof that a native worker received input. Core's
concrete Docker driver can report a private, invocation-bound non-dispatch fact
only after all its preflight/RPC children physically settle and no application
stdin write was attempted. The possible-write marker is set before the native
write, so partial writes, lost replies and cancellation after possible input
remain unknown. The original live host invocation validates the full normalized
ActionRequest/session and journals its exact terminal denial; generic driver
exceptions and copied/retired facts never establish non-dispatch. Original
cancellation and private-delivery policy still propagate after factual storage.

The local CPython POSIX boundary recognizes only native ENOENT/EACCES/ENOEXEC
failures whose original constructor records the exact failed child and waitpid
status. A delivered Process is retained before result publication and physically
reaped instead. Task-construction failure alone proves neither absence nor
cleanup: an exact native gated Task accepted by a failing factory is retained
and joined without admitting its payload. Opaque wrappers, ambiguous native
registry results and unsupported launch provenance retain uncertainty/debt.
They cannot produce a no-input receipt. A synchronous admission debt returned
to a direct caller does not create a new dispatcher-wide authority fence; that
caller still owns the unresolved debt and must not claim its settlement.

A request refused or cancelled before the acquiring CAS may retire without ever
acquiring an environment. The same encrypted request row retains immutable
original request/session IDs, pre-acquisition phase and retirement time. It is
not a verified physical release and has no fabricated lease. Atomic owner and
revision checks prevent retirement racing into acquisition, or a stale task
saving over the tombstone. Only authenticated admitted/quoted phases with no
lease, connection, session, control or action facts qualify. Acquiring, unknown
or any legacy possible-effect custody remains live and charged without verified
original physical cleanup. Release,
request reconciliation and expired-request maintenance expose these separate
retirement semantics; exact-ID reopen cannot restore quota or acquire again.

Failed local worker setup has a separate settlement path. It joins the original
setup and physical close, and reloads the durable row under the session lock.
Foreground settlement requires its current Host grant. A narrow revision CAS may retire an acquiring row
with no accepted lease only when that exact original setup proves physical
retirement. Its response uses `acquired: null` and
`setup_cleanup: "verified_original_physical_retirement"`; it makes no claim that
acquisition had no effect. If a lease was accepted before setup failed, normal
verified release settles that same lease. Eligible maintenance of an already
accepted fixed lease uses its existing cleanup authority without minting a new
foreground grant; maintenance does not retire failed setups with no accepted
lease. Unknown cleanup, stale foreground authority or a
failed storage acknowledgement retains charged custody and the original setup
for a fresh permitted release or request reconciliation. Original setup and
credential-bearing driver maps are pruned only after durable settlement.


Persist the admitted request and accepted quote before acquisition. Quotes bind
exact constraints, owner, region, pinned image, lifetime and cost ceiling. A
lease identifies its accepted quote. Unknown acquire outcomes retain the same
request ID and require reconciliation. Failed/expired resources are not
released resources; retain cleanup custody until physical release is proven.
Unknown actual cost is represented as unknown, never zero.

Pass `DriverConnection` directly into driver open. Host and driver validate
lease and driver IDs, session bounds and expiry before using credentials.
Credentials and private endpoints never enter generic serialization or audit.
All endpoints require authenticated transport; connection loss does not grant
permission to resume. Initial leases have fixed expiry; there is no implicit
renewal through inspect or reconnect.

One controller owns a session. Every action binds a current observation,
control epoch, action ID and deadline. Validate these immediately before an
effect, plus screen bounds and supported actions. Deduplicate accepted actions;
unknown outcomes require status reconciliation instead of replay. Stop fences
input and begins cleanup; process termination remains a distinct lifecycle
operation. A human takeover drains/reconciles accepted actions, advances the
epoch and suspends agent observations. Explicit handback revalidates the screen.

A model click does not establish permission for its side effects. Enforce
network destinations and sensitive operations at the application/egress
boundary. The browser environment has no host filesystem mounts, Docker
socket, cloud metadata access or inherited operator credentials. Remote
providers must meet the same restrictions or decline the capability.

## Provider capability and delivery matrix

| Implementation | Existing ownership | Initial delivery gate |
| --- | --- | --- |
| Local Docker | Core #3709 | Persistent CPU browser, pinned image, bounded resources and lifetime, authenticated connection, restricted egress, Stop/takeover, artifact transfer. Real daemon evidence. |
| Runpod | cloud-runpod #43 | Separate environment adapter; verify actual available CPU/desktop substrate and costs. Do not treat an inference pod as a visual driver. |
| Azure | Core #3713 | Existing cloud-azure repository is archived. Reactivation or replacement ownership is an explicit prerequisite, followed by a viable desktop/browser substrate. |
| AWS | Core #3714 | Establish package/substrate ownership before claiming support; provider adapter must meet the same conformance suite. |
| Local native | Core #3717 | Separate opt-in host-control grant and exposure boundary; excluded from initial release closure. |

No paid cloud resource is created without approval for its concrete resource,
region and spend bound. Docker plus one demonstrated remote provider gates the
first release. Parent closure additionally needs AWS/Azure/Runpod evidence or
an explicitly accepted scope decision; adapter class names do not count.
Credential-profile persistence (#3716) is a separate opt-in follow-up.

## Shared product surface

The console's Artifacts chat-header action opens the shared expandable panel
on the right. Its library reads current heads from the authenticated service;
search matches decrypted title, file name and media type in bounded pages with
query-bound continuation. It creates no plaintext metadata index. Empty search
pages can have a continuation when more encrypted metadata remains to inspect.
Uploads and new text drafts use the same immutable publication/receipt state
machine as edits, and remain unsaved until a verified receipt arrives.
Artifact cards open the same reusable panel from chat, uploads, tools and
workflow outputs. Text/Markdown/code editing commits a new immutable revision;
image/PDF source downloads use authenticated revision-bound routes. Configured
local previews render the first page/frame inside a pinned Linux Poppler/Pillow
container. Each process tree shares 512 MiB memory with no swap, half a CPU,
16 processes and an eight-second independent supervisor deadline. An app-wide
two-job pool admits source reads before decoding, retains uncertain cleanup
slots and refuses excess work without queuing. The host receives bounded raw
RGB and encodes a fresh PNG with stdlib code; the panel admits at most two
1024-edge/one-megapixel derivatives per document. Original compressed sources
never enter a browser decoder. The same current READ/privacy lease and
per-artifact erasure fence cover rendering through the actual final response
send. Missing or unsupported local sandboxes retain source-download behavior.
See [renderer installation and bounds](../../kestrel_sovereign/artifacts/preview_worker/README.md).
HTML previews need isolation and cannot share host credentials/origin.
No untrusted artifact script executes in the app origin.
The panel shows dirty, saving, saved, conflict, unknown and failed truthfully.
A publication receipt is required for saved state.

The artifact workspace broker negotiates only the SDK WorkspaceTransfer
extension on the exact governed paused session. Host tools and authenticated
`/api/artifacts/workspaces` routes independently bind `artifacts.transfer`
plus READ/WRITE and the explicit `visual.transfer` grant from the same original
caller. Both contexts retain matching tenant/principal/agent and overlapping
deadlines; neither context promotes the other's grants. The lock order is
original shared privacy, artifact authority, visual authority/session snapshot,
then database. The retained visual checker also restricts canonical repository
guards through COMMIT. No public host path or shell fallback is accepted.

Exports select explicit regular files under at most 32 files, 128 KiB per file
and 2 MiB total. They stage and publish into the existing ArtifactService,
with a canonical publication key and a transfer-request digest in provenance.
Imports verify an exact pinned source revision/manifest and its byte hashes
before fresh atomic installation. Transfer IDs, workspace IDs and request
deadlines are explicit before the first attempt; unknown outcomes reconcile
the same IDs rather than silently replaying or changing targets. A durable
publication receipt remains recoverable after source computer destruction.
Retirement uses the already retained session/transport without minting fresh
data authority, and cleanup status is separate from saved ownership. HTML
source can be edited as inert text in the shared panel; it never executes or
renders as a browser document there.

First-party producers require `ArtifactsFeature.artifact_bridge_api_version`
3. `async with feature.artifact_operation(request=None) as operation` yields
one typed retained `ArtifactOperation`: `service`, `context`, fixed `expires_at`
and synchronous `check_current`. Service methods still check each action.
The checker is valid only inside that original lexical frame and can restrict
an independently owned consumer transaction immediately before COMMIT.
`feature.artifact_response(request, build, check_current=original_consumer_check)`
calls `await build(operation)` and retains original artifact custody plus the
consumer restriction through the actual final ASGI send. A workflow wrapper
must separately retain its original independent run resolver through that
Response's ASGI call. A closed resolver or copied context cannot grant later
delivery; a run lease never becomes artifact authority. Consumer restrictions
must synchronously return None or raise. Candidate Core availability is an
explicit installation gate; consumers never fall back to private feature
fields or another content store.

Artifact and visual tool payloads also stay out of canonical plaintext
`a2a_tool_dispatches`, tool-call observability metadata/errors and security
decision summaries, including NORMAL and PUBLIC privacy modes. Those rows keep
operational names, decisions, error classes, timing and sizes. This diagnostic
rule does not replace conversation retention policy, authorize a tool, or
change the canonical encrypted source and its erasure semantics.

The legacy Workflows artifact metadata family,
`/api/workflows/runs/{run_id}/artifacts/{artifact_id}`, uses the same public
diagnostic classifier as artifact/computer routes. Optional automatic tracing
excludes it before span creation; native access logs and API error logs use
`/api/workflows/artifact-metadata` without IDs, query values or exception text.
This includes agent-prefixed and malformed descendant paths, including escaped
path separators and delimiters. Classification never changes routing, grants
or stored metadata. Other existing Workflows run, stream and control URLs are
outside this privacy rule; it is not a claim that every Workflows URL is private.

The computer view exposes session state, active controller, Stop and takeover.
It links outputs by artifact reference, without embedding lifecycle ownership.
Closing the view or losing its transport does not silently release or resume
the environment. Export and transfer always select an exact source revision.

### Manual human channel

Manual human control uses the published SDK human-control contracts. The host
SDK requirement is declared in `pyproject.toml` and resolved through `uv.lock`.
Each worker image uses its own exact hash-locked requirements; the legacy and
two-domain worker locks are separate inputs. The Dockerfiles verify the installed
SDK pin. Published SDK installability alone does not establish Core product
readiness: source review, CI, built-image/host acceptance and worker registration
remain separate gates.

Trusted visual configuration explicitly enables `human_control_enabled` and may
set `human_lease_seconds` from 1 to 120 (default 120). The original session owner
needs separate `visual.human.view`, `visual.human.input` and
`visual.human.revoke` grants. Takeover alone grants no manual view or input.
The authenticated `/sessions/{session_id}/human/{control_id}` routes open and
reconcile one fixed consumer lease; their `/observation`, `/actions`,
`/actions/{action_id}` and `/revoke` routes retain the original caller through
native dispatch and private delivery. No human endpoints become model tools.

The human channel needs the session's location to be granted at the time of
each use, not only when the session was admitted (#3712, rulings rv-3712-5 and
rv-3712-6). Local-only governs where data goes through this host, not who is
driving, so once a remote session's location stops being granted, either
because processing no longer permits it or because the operator withdrew
`remote` from the permitted locations, lease activation, manual view and manual
input are refused with the agent path's destination error, and the session's
live lease is first retired through the owned fence-and-drain path. A refusal
leaves that retirement to a Stop, takeover, handback, release or revocation
that has fenced the session since the refused request read it. A Stop,
takeover or handback that fenced just before the refused request read it, and
has not yet recorded itself, can still be superseded by that retirement. It
returns 409 `visual_conflict` before it records anything, and the lease is
retired either way. Sending the same request again is safe and completes it.
The console reports that the operation did not complete; it sends a Stop again
only as a new request once status is refreshed, and resends a takeover or
handback as the original request (rv-3712-8; #4781 tracks closing the window).
Stop, takeover
and release do not need the location to be granted: each only reduces what the
remote machine receives, and refusing one would strand a paid remote machine.
Release of an admitted session is never refused because its location is no
longer granted or no longer permitted by processing. Handback does need it, so
the agent never gets back a session whose location is no longer granted. The
channel's status, and the status of a manual input whose outcome was not
recorded, still go to the remote machine: they are metadata reads, never a
frame or input. To use the channel again, restore cloud processing and the
location grant, then take over again, since a retired lease cannot reopen and a
new one needs a fresh takeover; or release the session.

The console opens the view only on request, arms manual input independently,
and offers explicit screen keyboard focus. Each pointer, text or key submission
consumes one fresh human frame and retains its original action ID until receipt
reconciliation. Unknown outcomes do not permit replay. Both agent and manual actions use the
same one-shot prepared-to-dispatched CAS; a host action proven never to have
entered the driver receives an original terminal denial. Stale worker frames
also journal a terminal denial under the original action ID. Neither path
relabels an accepted or ambiguous input as effect-free. The short fixed lease
cannot renew, reconnect or change consumers; a new consumer needs a fresh
takeover epoch. Human navigation and background egress are refused. The browser
keeps its sandbox, network isolation, resource limits and private Unix transport;
no public CDP/VNC listener, host desktop or operator credential is forwarded.

Human observations and inputs have distinct namespaces and encrypted custody.
Their pixels never enter the agent observation path, generic status, conversation
history or artifact export. The worker journals accepted input, exact pre-effect negative receipts and keyed content
digests without raw input or pixels, and refuses to adopt a prior incarnation's
journal. Priority Stop, revoke, expiry, handback and release fence admission and
physically drain accepted inputs and private send children before acknowledging
retirement. Cancellation cannot detach an accepted send; already transmitted
network bytes cannot be recalled, and a lost acknowledgement remains uncertain.

Human control history retains its original encrypted request, lease and channel
identity indefinitely. The private-record capacity limits live custody, not the
lifetime number of channels. An indexed HMAC session projection is populated
only from authenticated original human facts and the same canonical request row.
History ceases to count only when that row has both released phase and a verified
released lease, and no unresolved action for that session remains. Stop, revoke,
expiry and inventory absence never free capacity. Unknown formats or unmatched
legacy records remain charged. Verified physical destruction settles the original
worker/channel owner; an independently unresolved action remains charged even
then. No original channel payload or anti-resurrection tombstone is deleted.

Closing the view purges its pixels and requests channel revocation. It does not
resume agent control. After manual Stop, workspace export remains private and
fenced. Handback requires the operator to confirm that the screen is ready to
share, retires the human channel, purges retained human frame metadata and obtains
a fresh agent observation. There is no automatic secret detection or redaction.

## Private local two-domain profile v2

The unregistered `local-two-domain-worker-v2` profile keeps the browser offline:
its network mode is `none`, it publishes no ports, and its fixed worker/control
Unix endpoints share only the nonce-owned IPC volume. The browser sandbox,
separate UID, capability removal, read-only root and original Host admission
checks remain required. Setup metadata does not grant a live session.

Lifecycle withdrawal fences input immediately, then drains the original browser
and transport handles. The pinned Playwright browser close has a 30-second
budget, the browser process has a 40-second shutdown watchdog, and the Host
allows 50 seconds for the original container wait. These cleanup budgets do not
extend the admitted session or permit another action. Release still requires
the original zero exit and confirmed resource removal; a timeout or nonzero
exit retains UNKNOWN custody and charged capacity.

The broker is trusted networked code on one fresh, nonce-labelled noninternal
bridge. Only that broker may attach. Its two fixed container ports publish
solely to distinct numeric `127.0.0.1` endpoints, authenticated by the original
host's dedicated mTLS identity and per-role leaf pins. V2 requires both images'
`core-sdk046-two-domain-v2` contract; it does not retry v1 on another network.
The supported Docker daemon's measured local bridge flags/options are checked;
dynamic subnet, gateway and status values are not assumed to be fixed.

A noninternal bridge can provide the broker a default route and outbound
host/LAN/public/metadata access, subject to host routing and firewalls. A
dedicated bridge and mTLS do not contain a compromised broker or promise broker
outbound isolation. The offline browser is the constrained execution domain;
no browser proxy, relay or arbitrary navigation path is added.

The original post-start inspect must prove the broker's exact CID/start,
single network attachment and complete two-port loopback map before application
credentials are initialized. The same original map is retained and rechecked
on the later bootstrap inspect and live checks; map replacement refuses before
a new RPC. Existing live network inspection requires the original network's
sole member to be that broker. These metadata checks prove neither listener
readiness nor a browser session, physical cleanup, usable Remote registration,
cloud provisioning or billing conformance. Each needs its separate native gate.

## Delivery and evidence

1. SDK #85 and Core #3707: contracts, owners, storage/policy decisions.
2. Core #3708/#3709/#3710/#3711: governed runtime, real Docker driver,
   authenticated transport and the shared artifact service/viewer/editor.
3. Core #3712: independently routed local/remote vision with explicit privacy
   and capability refusal. Existing LLM routing remains canonical.
4. Provider tickets and Workflows #39: remote conformance and canonical refs.
5. Core #3715: adversarial tests and an isolated Kite agent on the live path.

Required portability journey: publish revision 1 from Docker, release that
machine, reopen/edit revision 2 in the shared panel, materialize exact revision
2 remotely, and publish revision 3 under the same artifact ID. Verify owner
isolation, revoked authority, quota failures, stale control/edits, lost
acknowledgements, restart reconciliation and physical cleanup.

Follow the full-diff review and merge gates in [AGENTS.md](../../AGENTS.md).
For this epic's current implementation, the user additionally selected Claude
CLI Opus 5.5 before each PR, with GPT-6.1 Sol Codex review only if Claude tokens
are exhausted. That session-specific model choice does not replace the general
repository policy. Record the complete verdict for the exact candidate, fix
findings, and prove regression guards with failing mutations. Unit tests do
not claim real provider support or a completed live-agent journey.

### Original native result after turn retirement

The host captures `repository.original_action_result(scope, session, request,
guard=original_effect_check)` before its one-shot dispatch CAS. It seals one
existing prepared action row, original full session/request, initialized
repository/data key, native backing generation, and actual plain relation.
The CAS binds its exact new encrypted attempt payload before any driver input.
No SQL transaction, row lock or pool checkout remains held through driver IO.

The result owner exposes only `not_dispatched(original_dispatch_owner,
exact_native_fact)`. Core constructs the matched denied receipt from its
admitted immutable snapshot; no caller supplies SQL, a table, a callback,
replacement IDs or receipt content. The native writer uses the same sealed
SQLite/PostgreSQL terminal-journal engine as signal outcomes, with a separate
closed action-table profile. It can update only that existing owner/session/
action and exact old ciphertext, set its terminal pending projection, verify
the complete new ciphertext, and commit. It cannot create or resurrect a row,
change a frame/lease/control epoch, repeat input, or grant reads or delivery.
Native catalog/postmatch reads are bounded proofs of that one write.

Both host non-entry and concrete native no-stdin refusal require the same
original dispatch owner. Accepted subprocesses and terminal SQL/COMMIT/reset
owners are physically joined. The database retains a resource hold until the
lexical result owner closes; database close joins that hold before retiring
its original connection/key. Closing from the owner itself or while holding
its needed transaction refuses. A copied, unissued, closed, foreign-task or
rebound result owner cannot submit. Partial input, ambiguous transport and
lost application acknowledgements remain UNKNOWN and retain quota. A lost
SQL acknowledgement still escapes as its original UNKNOWN even if the host's
independent proven non-entry can settle the exact denied row.

Global turn retirement remains visible to all ordinary SQL, tools, network and
private delivery. The existing final-input checker also requires canonical
execution work on the exact original repository backend. Retirement itself
therefore fences Docker stdin even before task cancellation arrives. The fixed
terminal write obtains no new work admission.
Native schema/program/key/backing changes or a CAS conflict refuse and retain
original evidence; they never trigger a reload, replacement row, or retry.
SQLite also retains its conservative external data-generation rule: after a
foreign native commit, a retired result cannot borrow fresh ordinary work to
readmit the destination. Native COMMIT uncertainty keeps its original outcome
and cleanup owners. Agent and human actions have distinct closed result profiles.
The Core `_OriginalHumanActionResult` binds the complete
original human request, issued consumer/control lease and pixel-free frame;
it cannot use the agent profile or change private lease/control/session facts.
Both profiles share only the native writer, program, COMMIT/reset and original
hold machinery. Environment acquisition has its own closed positive and unknown
result profile in the same native engine; neither action profile grants it authority.

A never-acquired request whose global turn was cancelled before its retirement
write remains charged until a fresh genuinely admitted original-owner reconcile
performs the normal safe-phase CAS. Rebinding the retired turn cannot retire it.

## Optional remote control-plane source

Remote quote/acquisition/current inspect/release contracts require a matching
capability-bearing Core and vendor release plus SDK 0.45 or later. Installing a
historical Core version or the SDK alone does not enable a remote provider. There
is no registered CPU browser provider or silent fallback to an uncustodied create.

The source retains original quote/preparation/Pod identity and uncertain cost on
the canonical encrypted request row. Unknown create outcomes are reconciled under
the original ID and are never automatically repeated. An explicit foreground
RELEASE grant is separate from ADMIT; a cloud API acknowledgment is not proof of
physical destruction or billing end. Restart maintenance cannot synthesize that
grant and leaves unresolved custody visible. Authenticated remote browser bootstrap
and connection are unsupported by this source slice.
