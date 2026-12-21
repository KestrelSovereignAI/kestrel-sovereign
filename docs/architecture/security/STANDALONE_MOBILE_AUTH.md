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
The inspected Core baseline is `13b795db815b8fcd0058920e739e7552349f6a11`.

## Decision

Start with a Core-hosted OAuth authorization-code flow for the public native client,
using the system browser and PKCE through established OAuth libraries. A host that
supports this flow can use its configured browser sign-in provider to authenticate
the person; Core issues the distinct, narrow mobile grant. Offer this only on an
explicitly configured host with authenticated HTTPS, a supported browser identity
provider, a registered mobile client/redirect, and a working authoritative grant
and session-access store. A host without those conditions has no mobile lane.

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
   redirect. Keep one-use state and verifier with that attempt; validate the
   response issuer and state, then redeem only against the original host. Use
   the system browser and S256 PKCE, not an embedded WebView or a bundled client
   secret. A mobile link is navigation, not evidence of account ownership.
   Follow [RFC 8252](https://www.rfc-editor.org/rfc/rfc8252.html) and
   [RFC 9700](https://www.rfc-editor.org/rfc/rfc9700.html); use the established
   OAuth library's client/server flows rather than a custom protocol. App links
   must carry only the prescribed OAuth response, never long-lived credentials,
   session IDs, or chat data; the fallback page has no privileged operations.
3. For mobile approval, establish a stable host-local account from the verified
   provider issuer and subject, explicitly enrolled in the host's account policy.
   Reuse the host's existing stable principal if it meets that rule. Otherwise
   add vetted mapping as part of this work; do not derive one from an unverified
   email, provider display name, link value or old browser cookie alone. Even a
   verified email is display/eligibility data, not a principal lookup or a reason
   to merge two provider subjects. Prove distinct subjects that present the same
   email do not inherit each other's grants. Require
   explicit browser confirmation of the selected host, client and allowed agents
   and actions; recheck account eligibility at approval/redemption. Browser consent
   is an authenticated, CSRF-protected POST; no consent via navigation. For the
   first slice the host preconfigures account/agent policy; a client request may
   narrow it but cannot expand it. Provider credentials remain with the host.
4. Core exchanges the one-use, short-lived code for an opaque access credential
   and, if enabled, a rotating refresh credential. Grant state lives in durable
   host-owned SQL: stable grant ID/generation, account, logical host and exact
   resource, public client, allowed agents/actions, expiry and revocation state.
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
non-sovereign caller and the checked grant through the original Core service call;
never substitute a server operator credential for the user's turn.

| Operation | Effective server check |
|---|---|
| Discover agents/capabilities | Return only agents the grant and **current** host policy allow. Advertise actions effectively available to this account on that agent; unknown/omitted capabilities are off. No console inventory as a fallback. |
| List/search/read history | Filter by the authorized account and agent in the store before ordering/paging or exposing previews/counts. Bind cursors to that scope. For an explicit ID, prove canonical existing-session membership and current account access before returning any messages. |
| Continue a conversation | Require an explicit canonical ID. Resolve and authorize the existing persisted session under the same owner/generation fence used by storage/stream admission, and apply privacy-mode policy, before runtime admission or content delivery. No implicit newest thread, no empty-ID fallback, no access based on an echoed header. Missing vs inaccessible sessions are indistinguishable to a caller without access (same 404 shape). |
| Start/stop | A first-slice `new` operation, if enabled, is separate and creates a session plus its account-access record together. Continue never creates one. Stream cancellation is limited to the caller's own authorized invocation; the existing host Stop control is not granted. |

Use a server-owned session-to-account authorization relation in the canonical
store (or prove an existing equivalent). Scope it by host, stable account, stable
agent ID and canonical session ID; display names, first speaker, provenance and
session-ID possession are not permissions. For the first milestone use explicit,
auditable access records for fixture sessions; do not automatically assign legacy
sessions without proven ownership, or expose all history as a default. A migration
or explicit authorized sharing workflow can be evaluated separately. Keep
participant information separate from session provenance and sponsored Frinz policy.

Enforce least privilege inside admitted sends too: effective non-sovereign tool,
slash-command, attachment and model policies must hold even when input is ordinary
chat. First slice needs no operator tools, raw exec, exports, host settings, or
privileged model/provider override. Preserve Core's turn, audit, budget and private
delivery rules. Recheck authority before committing a protected effect and before
delivering protected bytes, along the original response path. On grant withdrawal,
agent removal, expiry or owner generation change, stop further protected delivery
and cancel/fence the in-flight request. Already delivered bytes cannot be recalled.
Reuse request-lifetime/delivery fencing patterns; don't hold a database write
transaction open across inference or a slow mobile connection. Prove the revocation
ordering at the actual effect and delivery boundary, not a client-visible timeout.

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

The SDK wire-contract slice can proceed without settling OAuth endpoint spellings,
grant store schema, native app-link registration, or token lifetime defaults.
Core owns those implementation decisions and must review their proof before anyone
builds standalone integration. No app, authority, or endpoint was enabled by this note.
