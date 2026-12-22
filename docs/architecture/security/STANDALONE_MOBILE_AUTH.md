---
type: Architecture Spec
title: Scoped authentication for standalone Kestrel Mobile
description: Proposed Core authorization boundary and proof gate for the first standalone mobile integration.
resource: /docs/architecture/security/STANDALONE_MOBILE_AUTH.md
tags: [docs, architecture, security, mobile, oauth]
status: draft
owner: architecture
canonical: false
generated: false
privacy: public
---

# Scoped authentication for standalone Kestrel Mobile

Status: **design only; the standalone integration build remains blocked.**
Tracks [Core #4638](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/4638),
under [epic #4637](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/4637).
Implements the boundary requested in [Meridian ruling `rv-mobile-4637`](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/4637#issuecomment-7921314238).
Only successful proof on [Core #4639](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/4639)
can unblock the standalone integration in [#4642](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/4642).
The [binding mobile-auth ruling `rv-mobile-4638`](https://github.com/KestrelSovereignAI/kestrel-sovereign/pull/4643#issuecomment-7921884970)
and the execution-boundary requirements below apply from the first implementation slice.
The inspected Core baseline is `13b795db815b8fcd0058920e739e7552349f6a11`.

## Decision

### Owner parity amendment — `rv-mobile-4639-parity`

Jason's revised product boundary: an owner's phone continues the same
canonical web conversations and follows the same account permissions.
Invited participants have enumerated session permissions on **both** clients.
Device onboarding uses browser sign-in and one approval, never a typed or
pasted operator/host key. A host without a verified browser identity provider
does not offer the first mobile flow; pairing is separate.

The tier, account and current grants are assigned by the host to the verified
issuer and subject, never by email, the app or the account itself. Owner
parity is parity with that signed-in account, not Sovereign-key authority.
This amendment takes precedence where this document otherwise describes all
mobile conversations as invitation-scoped and independently partitioned.
For the first proof, bind the owner device to a provisioned, existing
canonical web UUID and use the ordinary Core transcript. Do not copy it
or introduce a mobile-only copy. A new conversation, advanced console
operations and tools are not required in this proof or authorized by it.
Invited sessions retain the two-way memory/derivation isolation below; the
web must consume the same scoped policy and must not expose legacy or
agent-wide operations to invitations.

Owner grant/access checks at protected writes and revocation must share the
canonical conversation database's commit domain. A separate mobile DB
cannot fence the console store. An enforced one-process SQLite lane may
prove this first; it must refuse a second owner and fail closed on loss of
custody. Shared or multi-worker mode requires a separately proven native
transaction-bound fence. No SQL transaction is held through inference or
transport I/O. Check authorization at actual reply admission, cancel
in-flight work on revocation, and distinguish already admitted bytes from
any bytes newly admitted after the revocation commit.

Prove the owner starts in web, continues the exact same session using a
browser-approved device credential, and reads the same committed row again
through web after restart. Prove after a separate mid-turn revocation that
no late assistant row or reply can be newly admitted. Run these on both
isolated Core hosts. Also prove invited web/mobile parity, no cross-lane
JWT/key fallback, and the scoped denials below. Keep #4642 blocked for
recorded end-to-end evidence and its review; leave Frinz #916 and the
WhatsApp path out of this work.

Start with a Core-hosted OAuth authorization-code flow for the public native client,
using the system browser and PKCE through established OAuth libraries. A host that
supports this flow can use its configured browser sign-in provider to authenticate
the person; Core issues the distinct, narrow mobile grant. Offer this only on an
explicitly configured host with authenticated HTTPS, a supported browser identity
provider, a registered mobile client/redirect, and a working authoritative grant
and session-access store. A host without those conditions has no mobile lane.
The lane is disabled by default. The first upstream provider is Google's configured
OpenID Connect integration; a standards-conformant local issuer may stand in for it
in the isolated proof, without qualifying a production provider deployment.

The app is a client of the selected Kestrel host. For example, it drives agents
running on a Mac over trusted HTTPS on the local network or a supported secure
remote path. The host runs the agents, retains their state, and applies its own
approved model routing (on that host or to a configured provider). No phone
model, cloud copy of the Mac's agents, or unauthenticated public relay is required.

Do not add QR/device pairing for the first slice. It would solve an additional
providerless-host bootstrap problem and still need the same host trust, account
binding, consent, credential lifecycle and resource authorization. A later
pairing flow must converge on this same grant and cannot issue operator authority.
This design also does not change Frinz auth or depend on [Frinz #916](https://github.com/KestrelSovereignAI/frinz/pull/916).

### Why existing credentials are not sufficient

| Existing boundary | What to reuse, and what not to reuse |
|---|---|
| [Console browser sign-in and JWT](../../../kestrel_sovereign/endpoints/auth_oauth.py) | The configured browser provider can establish identity upstream. The existing console session stores email, and the existing JWT contains `sub`, `name`, `iat` and `exp`; neither is a durable per-device, per-host and per-agent grant. Reuse the provider integration, not its email-only session as sole proof of a stable mobile account, and not `/auth/token` as the mobile exchange. |
| [Core request middleware](../../../kestrel_sovereign/server.py) and [caller context](../../../kestrel_sovereign/auth.py) | Preserve the existing console and peer lanes. A generic `AUTHENTICATED` caller alone is insufficient for this surface. Sovereign keys and delegated operator keys have sovereign standing in their authorized contexts; never ask a mobile participant to enter, retrieve or store either kind. |
| [Native MCP authorization server](../../../kestrel_sovereign/mcp_server/oauth.py) and [grants](../../../kestrel_sovereign/mcp_server/grants.py) | Reuse the design and factor out demonstrably transport-neutral helpers where that removes duplication. Existing pending consent, exact-resource code/PKCE, durable token rotation/revocation and delivery custody are precedent. The MCP tokens, scopes, grant rows and authority type are not mobile credentials, and mobile tokens must not work at MCP resources. |
| [Agent discovery](../../../kestrel_sovereign/endpoints/models.py), [history](../../../kestrel_sovereign/endpoints/conversations.py) and [stream](../../../kestrel_sovereign/endpoints/agent.py) | Reuse Core service behavior under a genuinely scoped boundary. Current console discovery can list the host's agents, and history routes address an agent's storage. The stream's general-purpose resolution and echoed session ID do not attest that a mobile account had permission to resume an existing session. No wildcard forwarding to the console surface. |

## Host selection and sign-in

1. The user explicitly chooses a host. The app validates normal platform TLS
   and saves the selected canonical public HTTPS origin and logical installation
   identifier as the host profile, then binds each auth attempt to that profile.
   The ID is a stable, non-secret value provisioned by the operator or created
   once in durable host-owned configuration, bound to the configured origin,
   issuer and resource. It is not a new trust anchor: only accept the identifier
   from metadata at the already confirmed, TLS-authenticated origin. A process
   restart, configured deploy or certificate renewal must preserve the pair.
   Labels, agent names, QR or referral contents, incoming `Host`/forwarding headers
   and discovered aliases are not authority. The host advertises its configured
   issuer and exact mobile resource; reject mismatches with the selected host,
   cleartext, invalid TLS, and cross-origin redirects for metadata, exchange or
   API traffic. If identity or origin no longer matches, stop using the profile's
   old grant, fence requests and clear its active state. Reprovisioning is an
   explicit new host authorization, never automatic credential or history
   migration. Core must pin the storage/config source and prove stable restart
   versus deliberate reprovision before acceptance. First slice: one canonical
   origin per host, no unvalidated self-signed/HTTP exception.
2. Register the native app as a public client with the exact, OS-verified HTTPS
   app link. Use the same configured app callback across Core hosts, with the
   auth attempt bound to the chosen host/issuer, resource, registered client and
   redirect. Keep one-use state and verifier with that attempt. Advertise and
   require the authorization response issuer ([RFC 9207](https://www.rfc-editor.org/rfc/rfc9207.html)),
   check issuer and state against the saved attempt, then redeem only against the original host. Use
   the system browser and S256 PKCE, not an embedded WebView or a bundled client
   secret. A mobile link is navigation, not evidence of account ownership.
   Follow [RFC 8252](https://www.rfc-editor.org/rfc/rfc8252.html) and
   [RFC 9700](https://www.rfc-editor.org/rfc/rfc9700.html); use the established
   OAuth library's client/server flows rather than a custom protocol. App links
   must carry only the prescribed OAuth response, never long-lived credentials,
   session IDs, or chat data. The fallback page drops callback parameters, uses
   `Referrer-Policy: no-referrer`, includes no third-party script or forwarding and
   never renders or logs callback data; redact query strings before ingress logging.
3. For mobile approval, establish a stable host-local account from the verified
   provider issuer and subject, explicitly enrolled in the host's account policy.
   Obtain that identity from a fresh, transaction-bound upstream OIDC sign-in
   with library verification of issuer, audience, nonce and expiry; construct the
   upstream redirect from the configured HTTPS origin, not forwarding headers.
   The console's email cookie or email allowlist (including wildcard/default)
   cannot authorize mobile. Enroll by verified issuer and subject only in a
   host-operator-managed mobile account policy; turns and clients cannot edit it.
   This is distinct from the verified-sender record, and admission never grants
   sender standing. There is no email bootstrap in the first slice. Email is
   display data and never merges accounts. Browser consent is a CSRF-protected,
   authenticated, one-use POST.
   The approval record preserves the verified account, installation, issuer,
   resource, registered client, exact redirect and exact requested permission
   combinations. Recheck eligibility and the identical transaction at redemption;
   do not let the exchange substitute any authority. Current policy can narrow a
   grant; any expansion requires fresh consent. Provider credentials stay on Core.
4. Core exchanges the one-use, short-lived code for an opaque access credential
   and, if enabled, a rotating refresh credential. Grant state lives in durable
   host-owned SQL: stable grant ID/generation, account, logical host and exact
   resource, public client, exact allowed `(agent, operation, permitted values)`
   combinations, expiry and revocation state. Do not form a cross product from
   independent agent and action allowlists. Intersect with current policy when
   authorizing each operation. An unknown operation or parameter value denies.
   Use the host's existing credential-custody utilities and store no plaintext
   bearer in rows or audit events. Code consumption and refresh rotation must
   be atomic. Use short configurable access lifetime (initial proposal 5 min)
   and bounded cap on refresh idle/absolute lifetime (initial proposal 7/30 days).
   These are policy proposals for review, not deployed settings. Grant limits and
   request quotas apply before issuing persistent authority.

If there is no verified provider subject, registered callback, or ready store,
decline mobile auth. Do not fall through to an operator/bootstrap key, legacy
JWT, anonymous access, or Frinz auth. Never probe the public origin for credentials
or copy secrets from another host.

## Resource access and existing-session authority

Create an explicit Core mobile route boundary with a separate credential type,
strict method/operation admission and private response custody. A valid mobile
grant is not a console JWT and must not authenticate legacy routes. The mobile
boundary rejects query credentials, cookies, operator keys and mixed credential
lanes for resource operations. Browser auth is only for the prior consent flow.
Admit exact registered operations after canonical agent resolution; do not base
admission on raw alias paths. Direct and routed aliases, child processes and
request rewrites cannot widen it. Unknown agents/actions, unhealthy policy storage
and unsupported modes fail closed. For an admitted request, carry the typed
restricted mobile caller and the checked grant through the original Core service
call. Use a distinct caller lane, explicitly admitted only at named boundaries;
do not reuse the generic authenticated operator classification in provider policy,
command admission or invocation authority. Verified-sender standing is at most
`PRINCIPAL`, never operator or Sovereign. Reject any path that cannot preserve
this authority; never substitute a server operator credential.

| Operation | Effective server check |
|---|---|
| Discover agents/capabilities | Return only agents the grant and **current** host policy allow. Advertise actions effectively available to this account on that agent; unknown/omitted capabilities are off. No console inventory as a fallback. |
| List/search/read history | Filter by the authorized account and agent in the store before ordering/paging or exposing previews/counts. Bind cursors to that scope. For an explicit ID, prove canonical existing-session membership and current account access before returning any messages. |
| Continue a conversation | Require the exact explicit canonical ID and check current grant and access generations in the canonical store before runtime admission or content delivery. Do not accept row-number/time-gap aliases or perform implicit lookup or creation. An echoed header is a binding check only. Missing and inaccessible sessions share the same 404 shape. |
| Cancel | Only the caller's own authorized invocation. The existing host Stop control is not granted. New conversation creation is not admitted in this slice; sessions are provisioned explicitly by the isolated fixture. |

Add a server-owned, versioned session-access relation in the canonical store.
Scope each record by host, stable account, stable agent ID and exact canonical
session ID; carry its access generation separately from the credential's grant
generation. Existing request or conversation-change generations do not establish
ownership. First-slice fixtures use explicitly provisioned UUID sessions with
auditable access records; this is not a UUID restriction on the SDK's shared
opaque-ID contract. No legacy alias canonicalization, automatic assignment or
default agent-wide access. Historical access or cross-account sharing is separate.
Core mints each request invocation ID; any retry binding is scoped to the same
grant, agent and session. A client cannot reuse a console or other grant's
cancellation, replay or Stop namespace.

**Session-only context.** Core's current memory retriever is agent-wide; its
session argument is attribution, not isolation. The first slice reads only the
authorized conversation and operator-authored profile content that cannot be
derived or updated by any session or agent task. Inventory every context source
in the #4639 proof. Disable
cross-session recall, consolidated/agent-private memory, unscoped context sources,
and background memory/reflection writes for this lane. Do not try to sanitize
already assembled context. If a pipeline cannot run without these sources, do
not admit mobile sends on it. Isolation is two-way: persist mobile transcript
rows in a separately authorized partition not reachable by agent-wide retrieval,
reflection, consolidation, background indexing, unscoped history or derivation
on any lane. Do not opt those rows into the existing agent-wide history store
before its read paths demonstrably enforce the same boundary. For this slice,
no ordinary operator-console transcript access is implied; any future privileged
access must be separately designed and audited.

**No tools or commands in the first slice.** Default-deny before ordinary
agent tool permission or approval lookup and before command dispatch. No
inherited ALLOW/AUTO, unexpected approval queue entries, delegated/subagent work,
outbound sends, scheduling, attachments or model/provider overrides. Policy must
apply to the interpreted operation, not just the original API request. Keep the
approved grant in context assembly, turn, audit, budget, storage and delivery;
policy failure does not fall through to operator behavior.

**Effect and delivery fences.** Recheck the current grant and session-access
generations at admission and atomically with each protected durable effect (at
minimum user/assistant row persistence; prohibited tools, memory/deferred work,
and outbound effects must never reach their effect journals). A withdrawal or
generation change that commits first defeats a later effect. Do not persist a
reply after that authority is lost, and do not roll back rows already committed
under valid authority. Serialize protected chunk admission with withdrawal in the
authoritative delivery boundary; no chunk can be newly admitted after withdrawal
commits. Already admitted bytes may finish transport; no reclaim guarantee.
Cancel in-flight work, discard unadmitted chunks, and fail closed if the epoch
cannot be checked. The first proof must show this ordering at the actual effect
and delivery seams; if multi-worker fencing is not proven, that mode stays off.
Do not hold a database write transaction through inference or client I/O.

## Device lifecycle and independence

The adapter owns credential transport and secure platform storage. Keep the access
credential in memory when possible and any refresh credential in the platform's
secure storage, partitioned by host, account and grant; never in preferences, web
storage, QR links, debug output or bundle config. Serialize refresh per grant and
commit rotation atomically at the server. Reusing a spent refresh credential
revokes the family; on a lost/unknown refresh result do not retry a stale token —
clear local authority and reauthenticate. Removing account/agent access reduces
current rights without waiting for token expiry; expanding rights requires new
consent. A lost device is revocable through the trusted host administration path.

Online sign-out revokes the device grant and clears credentials, state and streams.
Offline sign-out clears local credentials immediately, reports that remote
revocation was not confirmed, and points to host-side device revocation; do not
keep a bearer around for deferred logout. Rotate credentials within the same stable
account without losing existing conversation access. Server restart does not
resurrect revoked credentials. Mobile state keys are **host × account × agent ×
conversation**. Switching context cancels current fetch/stream work before loading
another context and drops late results. Transcripts are not persisted in unprotected
storage. Log only safe operation/outcome data without tokens, codes, state,
verifiers, response bodies or conversation content; enforce redaction at HTTP
proxy/access logging and tracing before collection. No production changes here.

## Proof required to unlock the standalone integration build

Use a disposable real Core host with test identities, trusted HTTPS, and an
independent client harness (no standalone integration build), durable test storage,
and a second host with distinct identity/origin. Use synthetic data, no provider
spend if a local test route suffices, and no live sends. Store safe pass/fail evidence,
fixture versions, server revisions, and authorization outcomes, not credentials or
transcripts. A design review, mocked-only tests, or a successful sign-in alone does
not pass the gate.

| Boundary | Required positive and negative evidence |
|---|---|
| Host and consent | Deliberate host selection and one real browser authorization/exchange; prove the saved host identity survives a process restart and deliberate reprovision requires a new grant. Reject wrong issuer/origin, host/resource, redirect, state or verifier and unauthenticated or unapproved accounts. Reject invalid TLS/cleartext and do not silently move a request to another host. Code reuse fails. Verify exact callback handling without building the standalone app; native OS app-link/secure-storage behavior remains integration acceptance work. |
| Credential scope | Two accounts, two hosts, at least two agents. Grant sees only permitted agents/actions, rejects wrong-host use, revoked or expired grant, missing scope, unrecognized operation and unsupported route aliases. Reject operator, delegated, legacy JWT and MCP credential use in the mobile lane; reject mobile credentials in legacy or peer lanes. A successfully admitted chat still denies an operator-only command. |
| History/stream | Reopen an existing authorized session, send and persist a reply against that exact ID, then read it independently after restart. Denied account/agent/host cannot list, search, read, send or cancel on that session. Missing, unauthorized, malformed, stale-owner or mismatched continuation cannot cause runtime send, create a thread or expose bytes. Verify cursor partitioning and safe late-result rejection in the reference consumer. |
| Withdrawal and reliability | Refresh succeeds once, concurrent/duplicate refresh cannot fork a family, spent/expired/revoked tokens cannot restore access, and ordinary host/browser login remains unchanged. Test online logout, disconnected local sign-out and separate host revocation; revoke/change owner while a request is in flight and verify post-withdrawal non-delivery without affecting unrelated sessions. Deny if authorization/storage becomes unavailable. |
| Audit | Capture actual host and reverse-proxy/access/trace output from the fixture, confirm no raw credentials or transcripts. Establish positive/negative results on the original production-shaped HTTP boundary, not only class-level policy tests. |

Also prove same-email/different-subject separation, one-use consent, exact
approval binding through redemption, asymmetric agent permissions and restricted
values after policy narrowing. Prove another account's and the operator's fixture
memory never enters mobile context. Prove mobile rows cannot flow in the other
direction into another account, an unrelated console/channel turn, agent-wide
recall or derived reflection/consolidation output. Default-denied tool/command and deferred paths
produce no tool invocation, side effect or approval row. Prove request replay
and cancellation cannot cross the grant/session boundary. These are acceptance
tests, not assumptions about existing Core behavior.

Record the exact Core implementation, harness, fixtures and dependency revisions
on #4639. Have Meridian review the scoped-auth evidence before unblocking #4642;
changes to the checked authority or delivery boundary invalidate that proof.
Actual platform app links/secure storage, the configured identity provider,
deployment-proxy redaction and operator-device revocation are separate
integration/release checks; synthetic harness approval is not deployment approval.

The SDK wire-contract slice can proceed without settling OAuth endpoint spellings,
grant store schema, native app-link registration, or token lifetime defaults.
Core owns those implementation decisions and must review their proof before anyone
builds standalone integration. No app, authority, or endpoint was enabled by this note.
