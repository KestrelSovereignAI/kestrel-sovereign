# Local visual browser substrate

This is the pinned browser image and sandbox verification for Core #3709,
part of #3703. It contains Chromium, a synthetic offline probe and a private persistent
browser worker, concrete SDK adapters, contained workspace transport and a
bounded active-call HTTP relay. Host authorization, durable custody and artifact
publication remain the canonical host's responsibility. The local proofs below
do not establish a completed visual-computer product or remote-provider support.

Build and verify on an available local Docker daemon:

```sh
python scripts/verify_visual_browser_sandbox.py --output /tmp/kestrel-browser-evidence-new
```

The evidence directory must not exist. The check builds only the image context
in this directory, labels its image/container with a unique ownership ID,
verifies Docker's actual configuration before starting the browser, and removes
only those exact resources afterward. It retains a custody manifest, build log,
browser diagnostics and a screenshot of synthetic content. An interrupted or
timed-out Docker operation keeps `cleanup_confirmed: false`; inspect the retained
resource identifiers and label before completing cleanup. Do not use global
Docker prune commands. The probe's in-container OS deadline is 90 seconds.

The verified configuration uses a non-root `pwuser`, read-only root filesystem,
no host mounts or Docker socket, no container capabilities, no privilege gain,
private process/IPC/UTS/cgroup namespaces, bounded CPU/memory/PIDs and temporary storage,
no swap, the default runc runtime and the reviewed proc/sys path masks,
and `network=none`. `host-config.json` is the complete reviewed HostConfig
measured on Docker 29.8.2; Docker 29.10.2 applies the same bytes. It has local
log retention disabled and realtime scheduling denied.
Its bytes are pinned alongside seccomp; extra, missing or changed daemon fields
are unsupported until reviewed. The verifier does not accept arbitrary daemon
defaults. The process independently measures all five Linux capability sets,
supplementary groups and RLIMIT_RTPRIO; root group and realtime priority fail.
These profiles preserve LF bytes on Windows checkouts. Chromium must report its PID/network namespace and
Seccomp-BPF sandboxes active. A synthetic form edit/click must persist its
result, and public-IP and metadata-address connection attempts must fail.
This is a real browser/container test; it does not exercise an agent, production
tools, reconnect custody, provider conformance or host-managed egress.

## Provenance and updates

The base is Microsoft's Playwright Python **1.63.0 Noble** OCI image index:
`sha256:72bd171a9ffc2b4b59532aaa6210e21014d07093120dc25528870c0b840da1f0`.
The index includes linux/amd64 and linux/arm64; current local evidence covers
linux/arm64 only. Playwright and transitive Python dependencies are version and
hash pinned in `requirements.txt`. The official image supplies browsers and
system libraries; the matching Python package is installed separately.

`seccomp.json` derives from [Microsoft's v1.63.0 profile](https://github.com/microsoft/playwright/blob/v1.63.0/utils/docker/seccomp_profile.json)
(upstream SHA-256 `cc3e61cabda6bbc1e53e54d27ba4d55a9d3be829b6dd1a596f4a7b31b1cc7849`),
licensed under Apache-2.0 in `LICENSE.playwright` with attribution in `NOTICE.playwright`. The sole syscall-policy
addition is `chroot` in the existing user-namespace rule. Chromium's sandbox
needs it inside its new user namespace when all outer container capabilities
are dropped. Kernel capability checks still apply; neither `SYS_ADMIN` nor
`SYS_CHROOT` is added to the container. The upstream default-deny policy remains. The verifier pins the complete local
profile SHA-256 (`38c15179be39d9bc1aadf19b06618bdb0dd9137f531435ff306c8dccf3b59f19`)
and refuses any change before building or starting a container.
The unmodified profile refused Chromium's sandbox chroot on the tested host;
the amended profile passed with the Chromium sandbox enabled. There is no
`--no-sandbox` fallback.

For an update, resolve and record a new official image digest, pin the matching
Playwright package, regenerate the hash lock with its recorded command, review
upstream seccomp/license/NOTICE changes, update the reviewed policy digest and
inspect-field expectations when warranted, and run both the unit checks and this real
Docker probe. A passing probe does not by itself authorize visiting untrusted
websites: that release additionally needs the driver, current grants, isolated
egress, authenticated transport, control fencing and live evidence in #3708,
#3709, #3710 and #3715. See the [official Docker guidance](https://playwright.dev/python/docs/docker).

## Private worker

Run `python scripts/verify_visual_browser_sandbox.py --worker --output /tmp/kestrel-worker-evidence-new`
to exercise the same admitted container with a persistent page. This check
creates synthetic offline content, operates it over separate authenticated Unix
socket exchanges and confirms physical expiry without a close request. It uses
the same unique ownership labels, policy verification and exact cleanup as the
substrate probe. Evidence records source revision/dirty state and actual build
context hashes and actual process/Chromium sandbox admission evidence; expiry acceptance requires a normal exit at or after the admitted
expiry, not merely a stopped container. Its screenshot contains only the synthetic draft.

The image's `worker.py` accepts one trusted-host bootstrap through
`docker exec -i <exact-owned-container-id> python /opt/kestrel-browser/rpc_client.py initialize`.
Bootstrap JSON travels on stdin, includes a new 256-bit secret, a SDK-shaped
SessionRequest and at most 64 KiB of initial offline HTML. It must be submitted
only after container admission. Bootstrap is one-shot; an unknown initialize
outcome is reconciled against that container, never replaced with new custody.
The temporary secret file is removed before browser startup; a marker prevents
reinitialization. The socket directory is private and there is no published port,
CDP endpoint or environment/argv credential. Local Docker access remains trusted
host authority, not a capability granted to an agent.

Subsequent `rpc_client.py` stdin exchanges require that secret and bind one owner,
lease, session and control epoch. A fresh transport reaches the existing page.
Actions use the latest produced frame, bounded age, deadline and action IDs.
Accepted effects retain completed/unknown receipts and are never automatically
replayed. A lost observation response requires observing again. Unknown transport
results require status reconciliation; control retries reconcile with session
status. If an accepted input times out or its waiter is cancelled, the worker
fences and retires the session: cancelling a Playwright wait cannot unsend a
Chromium input. That session cannot report a successful pause or be resumed.
Pause and close remain available when the control-history budget is exhausted;
resuming is refused. Transport has four connection slots with a 20-second bound;
the trusted host must avoid holding idle slots and retain physical cleanup
authority if control transport is unavailable. Authenticated manual control uses
the same worker endpoint, priority socket and shared input journal. Pause fences
queued input before draining accepted work, suspends observations and advances
the control epoch; resume advances it again. Logical takeover fences the agent
with a paused human controller. Published SDK 0.45 provides the Human control
contracts; this worker implements `HumanTransport`. The host must explicitly enable the manual channel and bind
its original issued consumer lease. The built-image and host acceptance gates
below still apply. A frame is an observation identity, not a promise that autonomous
page content is static.

The offline profile supports screenshot, click, text, a restricted key set,
scroll and wait. The explicit HTTP profile also supports agent navigation;
manual human navigation remains refused.
Waits send no browser input: a wait that cannot fit its deadline is refused,
and an interrupted wait has a known denial without retiring a healthy page.
The maximum 10-second wait has a separate bounded scheduling allowance.
Navigation requires the explicit HTTP profile below; file bytes use the distinct
negotiated workspace extension. Clipboard and unrestricted exec are refused. Sessions last at most
one hour, with wall and monotonic expiry, bounded receipts and IPC, an async
retirement loop and an OS process deadline (up to ten seconds of teardown grace).
With the reviewed no-restart Docker configuration, process termination retires
its child processes. Lost worker state is not recoverable accepted-action state;
a replacement is a new session. The host must retain custody until physical
container retirement is confirmed. None of this is the host's authorization,
privacy policy, egress gateway, inference adapter or SDK provider/driver factory.

## Local SDK adapters

`kestrel_sovereign.visual_computer.docker` supplies separate
`environment_provider_factory` and `computer_driver_factory` SDK factories.
The host supplies an explicit local Unix Docker socket; inherited Docker
contexts, proxy configuration and operator credentials are excluded. Provider
settings require a private 32-byte `credential_key`, a `profile_id` of
`offline-v1`, and an `image` such as `local-worker@sha256:<configuration digest>`.
For this local profile the digest is the exact locally built Docker image ID,
not a registry manifest or multi-platform index digest. Build the reviewed
worker first; the adapter never pulls an implicit replacement.

The canonical reviewed profiles now live in
[`docker_profile`](../../kestrel_sovereign/visual_computer/docker_profile/).
The substrate verifier and installed adapters share those exact files. The
measured Docker 29.8.2 and 29.10.2 cgroup-v2 APIs change `OomKillDisable: false` to `null`
after start; the policy explicitly recognizes that serialization only in
running/exited states. Other changes to the complete HostConfig are refused.

A connection binds the full immutable container ID, image ID, PID, start time,
worker-generated startup nonce, owner and fixed expiry. One-shot bootstrap
checks the nonce before accepting the secret, closing the inspect/start race.
The private `control.sock` reserves two connections for status/action status
and control, independently of the four normal IPC slots. Takeover fences queued
input, drains accepted work, suspends agent observations and advances the epoch
to a paused human controller. It does not enable a public human-input or CDP
transport. An uncertain Chromium input still retires the browser and cannot
report successful takeover or resume.

The canonical host remains the only durable custody owner: encrypt
`DriverConnection`, retain unknown acquisition and action outcomes, enforce
released-request tombstones, and hold current authority/privacy guards through
all adapter calls and deliveries. Docker labels reconcile a retained request;
they do not authorize a caller or replace the host's released-request history.
Idle policy belongs to that host; this worker independently enforces its fixed
wall and monotonic expiry. No remote, x86_64, navigation, allowed egress,
clipboard or unrestricted exec capability is advertised by `offline-v1`.

Run the opt-in SDK acceptance with a new private evidence directory:

```sh
python -m scripts.verify_visual_docker_adapters \
  --docker-socket /absolute/path/to/local/docker.sock \
  --output /absolute/path/to/new/private-evidence
```

It drives the production adapters against the real daemon and Chromium,
reconnects to the same page, verifies actual pixels and deduplicated receipts,
occupies all normal transport slots before priority takeover, rejects stale
control, checks IPv4/IPv6 network denial, waits for physical autonomous expiry,
and verifies exact resource cleanup. Its screenshots are synthetic private
fixtures. This local proof is not a completed product or a remote-provider claim.

The adapters admit only Docker Engine releases on which every proof in this
document passed: 29.8.2 and 29.10.2 (`ADMITTED_ENGINE_VERSIONS` in
`docker_policy.py`), on Linux, aarch64, with the runc runtime. Both the browser
provider and the two-domain worker use that one check. 29.10.2 was admitted on
2026-12-26, after these all passed on Docker Desktop 29.10.2 (Engine API 1.57)
with cleanup confirmed:

- the substrate and worker proofs;
- the adapter acceptance with conformance capture;
- the egress and TLS proofs;
- a measurement of the two-domain worker's exact IPC volume and bridge network
  through its production checks.

Any other release is refused until those proofs pass on it.

Add `--conformance-capture` to also retain raw evidence for reviewing a Docker
Engine the adapters do not yet admit. Through the same explicit socket it
keeps `docker info` and `docker version` before the run creates anything and
again after cleanup, as the run's last Docker operation, whatever failed
after capture began (`conformance/daemon-*.private.json`). If the capture
cannot start (for example, `conformance/` cannot be created), the run fails
with that error and keeps no snapshots. These are daemon-wide: they
can contain host, proxy, registry and cluster settings, plugin lists, and
counts of every container and image on the daemon. It also keeps the exact bytes of every `container inspect`
reply that proves it describes this run's container (owner label, deterministic
name, immutable ID), at each lifecycle stage observed, before any policy check
reads it. Only inspections made through the boundaries the verifier attaches
are kept: its own, the provider's and its drivers'. The driver that the
provider builds inside its own `inspect` is not attached, so its inspections
are not kept. Apart from those daemon-wide snapshots and the build custody described
below, nothing about any other resource is written. A daemon whose identity or isolation configuration changes
before the final snapshot fails the run. The comparison covers its ID, version,
OS, architecture, kernel, runtimes and default runtime, security options,
cgroup version and driver, and live-restore setting. Only the start and final
snapshots are compared, so a restart that changes none of these, or a change
reverted between the two snapshots, is not detected. Without a final snapshot
that proves the same daemon, cleanup is never confirmed: its not-found replies
could have come from a daemon that never held this run's resources.
The capture's part of `custody.json` names the snapshot files and their
hashes and keeps the daemon facts in the private snapshots. A passing run's
result, with or without capture, still records the full `docker version`
reply (kernel, OS, architecture and component versions). A reply for the owned name that is not exclusively
the owned container, a missing created, running or exited stage, or a write
failure fails the run. Capture changes no gate: on a daemon the adapters
refuse, the run keeps both daemon snapshots and the refusal, and no container
exists to inspect. The capture is evidence for review, not a conformance
verdict.

Every run's `custody.json` stays `"custody_state": "provisional"` until all
Docker operations are over, then becomes `"final"` with `"outcome"` and the
primary, cleanup, capture and persistence failures recorded separately. A run
passes only with a result, certain custody, every owned-resource cleanup
confirmed, every custody and diagnostics write completed and, with capture,
complete evidence from one unchanged daemon. Cleanup checks ownership before
removal, and a failed step does not stop the next one. When several failures
occur they are raised together as one exception group, and none hides
another. An interruption (Ctrl-C or cancellation) instead keeps its own type,
and the other failures are attached to it as notes.

Custody is uncertain, and cleanup is never confirmed, after a Docker call
reports an unknown outcome or the run is interrupted (for example by Ctrl-C)
while its body runs: the interrupted CLI is reaped, but the daemon can still
complete the call after cleanup. A body call that the verifier cancels itself
during cleanup (the `exec` holding the worker's connection slots) does not
count: it acts only inside the owned container, and cleanup must still confirm
that container's removal. If the run's failure (its primary failure) records
a Docker CLI process the boundary could not reap, custody is uncertain,
whatever the error's type. If that slot-holding call itself ends with an
unknown outcome or an unreaped process, the run records it as a cleanup
failure rather than as uncertain custody. Cleanup is unconfirmed either way. A failed diagnostics
write is kept as a persistence failure beside the unknown outcome, never
instead of it. A failed custody write after
a confirmed release is also a persistence failure. Before removing a container
or image, including releasing the leased container, cleanup writes custody
naming it. If that write fails, the resource is left in place and cleanup
fails, naming it. The network fixture's peer containers and network are part
of the same cleanup. The run closes them once its network check is done. If
that close fails, the run fails with that as its primary failure, and cleanup
tries again. If the run failed before that close, its failure stays the
primary one and cleanup closes them. A failure in cleanup's own attempt leaves
cleanup unconfirmed. A run refused before any Docker operation (no Docker CLI,
or a socket path that is not absolute) writes no custody at all.

The worker image is built and retired by `scripts/visual_build_custody.py`,
which the visual product fixture also uses:

- It records which image store the daemon uses in `custody.json`
  (`image_store`: the storage driver and the snapshotter it reports), so each
  result names the store it was measured on. `custody.json` keeps no other
  storage detail; with `--conformance-capture`, the
  `conformance/daemon-*-info.private.json` files keep the full `docker info`.
- Before the build it writes every image ID on the daemon to
  `images-before-build.private.txt`, so a run killed before cleanup still
  leaves what tells its build's images apart. To account for its removal,
  `custody.json` can also name images and containers that are not the
  run's: images that arrived during the build (the pulled base, with its tags
  and digests), untagged images that appeared with the step that created
  each, the untagged parents a removal could prune and those not proven the
  run's, any image a removal took beyond the run, and the first 12 characters
  of the ID of each container it refused. Its `owned_images_found`,
  `owned_images_left` and `owned_containers_left` list, by full ID, every
  image and container that carries the run's label. Docker copies that label
  into containers run from the run's image and images built from it, so these
  lists also name any that another client made that way.
- It builds with `--force-rm --no-cache`.
- It finds the images and containers that carry the run's label, tagged or
  not.
- It removes the image the run's tag names, through the tag, once it carries
  the run's label. Untagged parents are pruned only when each is proven to
  have appeared during the build; for a build whose end was not observed,
  that means between its start and the cleanup.
- It then checks the images that disappeared from `docker image ls -aq`
  against the ones it proved: that image and the parents it may prune. An
  image removed beyond those, or a proven one left behind, fails cleanup and
  is not repaired. This works the same on the classic and containerd image
  stores (ruling rv-4674-1).
- Removal by image ID is not done (#4670). If an unfinished build got as far
  as tagging its final image, that image is removed through its tag as
  above, which prunes the parents that appeared since the build started.
  Any other untagged image the build committed is recorded, never removed.
  A build whose end was not observed, such as one with an unknown outcome,
  never confirms cleanup.
- The image step forces no container. Containers are removed by the steps
  that made them: the release, the network peers, and a scenario's own
  servers, each with its own ownership proof. A container still on an image
  carrying the run's label when the image step reaches it, such as one a failed release left, is
  refused: the label it carries is copied from the image by Docker, so it
  proves nothing about who made the container. It and the image are both
  left, and cleanup fails. (The product fixture, whose host may leave
  containers behind, does force those, on its isolated daemon.)
- `custody.json` is written before each removal, naming what it removes; a
  removal it cannot name is not made.

Run it only on an isolated, disposable daemon. If the run's tag is moved to an
image that keeps another tag, the run's image is left and cleanup fails, but
the moved tag is neither named nor repaired (#4670). Another client deleting
its own image during the removal also fails cleanup. A container or image
another client makes from the run's image carries the run's label and passes
the label checks: if it takes the run's tag before the run inspects the
image, it can be recorded and removed as the run's image.

An interruption during finalization is not survived. The interrupted Docker
call is reaped, but the remaining cleanup steps and the final snapshot do not
run, owned resources can remain (the containers and network carry this run's
owner label, the image its proof label), and
custody stays provisional. The same holds while finalization is joining a body
call. The body's own failure then survives only as the interruption's
implicit context and is not written to custody. A provisional record is an
unfinished run, never a verdict.

These behaviours are shown only by synthetic tests; no daemon has exercised
them. Only the cancellation and reaping tests replace Docker below the
boundary's real `invoke`. The rest replace `invoke` itself, so they do not
exercise the boundary's own ownership and cancellation handling. No test
drives a run past container acquisition, so the run's own hand-off of its
body call and network peers to cleanup is untested.

A final `passed` artifact alone is not a successful run: a write can take
effect and then fail. Require a successful verifier exit as well as the final
record, and review the evidence independently. A failed or unknown exit leaves
the artifact untrusted; writes are not proven atomic or crash-safe.

Image cleanup inspects ownership and then removes by tag, so the tag could
change between those operations. Each run's tag is unique to it, so only an
actor deliberately retagging that exact tag can cause this. Run the verifier
only on a daemon you control, where nothing else acts on its resources, until
cleanup is redesigned to eliminate that race.

Network refusal checks use only a uniquely labelled server on an owned internal
dual-stack Docker network. A separate bounded peer proves both inspected IPv4
and IPv6 listeners are reachable before the unchanged `network=none` browser
attempts those exact addresses. The standalone sandbox verifier uses the same
fixture. No public, metadata-service or operator-LAN destination is probed.
Missing IPv6 fixture support fails the check; it does not silently reduce the
claim to IPv4. Peer containers have fixed process deadlines and resource bounds,
and cleanup verifies the original native container/network IDs and labels.


## Negotiated workspace transport

The worker pins published SDK `0.45.0` in its normal-index hash lock and requires
the `io.kestrel.visual-computer.worker-contract=sdk-0.45-human-v1` label. Core
declares SDK `>=0.45.0,<1`. The Dockerfile checks that the installed dependency
satisfies the worker pin and exposes the human contract. Source changes still
require a new built-image proof and complete host acceptance; a resolved SDK
lock alone does not establish that this Core successor is released.
Older images are refused rather than claiming their file-transfer capability.
The driver implements the SDK's `WorkspaceTransferProvider` extension;
`workspace_transfer()` returns a distinct transport with all standard prepare,
read/write, status, release/abort and commit methods. The host artifact service
must hold its exact current owner/privacy/session guard across every call.

The trusted host also injects `workspace_guard(session, original_transfer_id)`
from the same original-call borrower machinery, with a separate workspace
purpose. Every prepare/read/write/commit/status RPC borrows that retained checker
on an owned child task through async inspection, process launch, final stdin
write and private reply. Priority control cancels and joins workspace borrowers
before fencing the worker. A pre-dispatch revocation sends no new file command;
post-dispatch uncertainty retains the original transfer ID for reconciliation.
Release/abort can retire retained original IDs without fresh data authority;
that cleanup path cannot read or install new bytes. SDK signatures are unchanged.
Bare SDK callers still supply their own authorization responsibility.

Data requires a paused session with controller `none`, current epoch and live
transfer/session expiry. Takeover fences data; authenticated cleanup remains
available for retained partial state. The explicit `browser` workspace exports
`document.html`, a frozen HTML source snapshot of the current browser DOM.
HTML remains untrusted source, not an approved active renderer. Export IDs
freeze once; released IDs cannot export again. Imported workspaces are fresh
named targets; a complete identical retry returns the original receipt.

Every path uses the SDK's alias/path validation plus descriptor-relative
`O_NOFOLLOW` directory/file opens. Reads require owned regular files with one
hard link, same filesystem, stable metadata, size and digest checks. FIFO,
symlink, device and hard-link exports are refused. There is no archive or glob
expansion. Imports use exclusive file creation, verify the exact manifest tree,
and install through Linux `renameat2(RENAME_NOREPLACE)`; a racing target cannot
be replaced. An unknown installation receipt reconciles the original intent
and actual installed tree without another installation. Partial content never
becomes a live workspace and is removed by explicit abort or physical lease
retirement.

Limits are 32 selected files, 128 KiB per file, 2 MiB per transfer, path depth
16 and 1024 UTF-8 path bytes, 64 transfer IDs and 16 MiB reserved managed content
per worker. Completed workspaces retain their quota until lease retirement.
The outer tmpfs/resource limits still apply. This transport does not mount or
address ambient host files and does not publish an artifact itself.

## Bounded active-call HTTP profile

The offline profile remains the default. An explicit private `network_policy`
setting on both factories selects up to eight exact HTTP(S) origins and GET/HEAD
methods; the provider's computed `profile_id` binds that policy digest. Normal
settings contain `origins`, `methods` and an `address_pins` mapping from each
hostname origin to one explicit trusted public IPv4 address. For example,
`{"origins":["https://example.com"],"methods":["GET","HEAD"],"address_pins":{"https://example.com":"93.184.216.34"}}`
describes an operator-maintained pin, not a verified current service address.
Literal IPv4 origins pin themselves. Missing, extra or nonpublic pins and
unmeasured IPv6 egress are refused. Runtime libc DNS is never scheduled: its
accepted OS resolver work could outlive task cancellation. The gateway connects
only the admitted literal address, retaining the original HTTP Host, TLS SNI
and normal certificate validation. DNS changes require a newly admitted policy.
No ambient proxy,
cookie jar, authentication header, operator profile or retry is used.

The browser still has `network=none`. A private authenticated relay carries
bounded HTTP jobs through the exact session, control epoch and action ID to the
host gateway. The trusted host injects its `egress_guard(session, action_id)`
lexical callback. An owned child task holds the original operation's authority
and privacy lease across each job; synchronous current checks run before
connect, request send and response delivery. Another owned child retains this
same guard for every input, including offline input, through asynchronous
container inspection and the final stdin write. A guard rejection before that
write sends no input; transport loss or revocation afterward remains unknown.
The bare SDK adapter does not replace its caller's authorization responsibility.

Only the original active `act` RPC can admit jobs. Its closure cancels and joins
all gateway work and seals worker response handlers. Idle pages, waits, observe,
status and background requests acquire no HTTP authority. Stop and takeover
close accepted sockets and drain Chromium fulfillment handlers before a
successful fence. Cancelled CDP input or uncertain response fulfillment still
retires the worker; cancelling a waiter cannot unsend a browser effect.

This deliberately narrow profile refuses redirects: Playwright's routing API
does not intercept every redirect hop. It also refuses credentialed browser
requests, Set-Cookie, compressed responses, attachments, protocol upgrades and
informational responses. Service workers and downloads are disabled;
WebSocket routes close, WebRTC constructors refuse, and unsupported non-HTTP
channels have no gateway. Chromium's independent network namespace denies
direct TCP/UDP and DNS. No unauthenticated CDP or browser socket is published.
Per action limits are 16 HTTP requests, 4096 URL characters, 16 KiB response
headers, 128 KiB per response body and eight seconds per job, within the action
and fixed lease deadlines. Request URLs, query values, headers, bodies and
remote exception messages never enter normal gateway logs or audit output.

Run the explicit controlled test with a new private evidence directory:

```sh
python -m scripts.verify_visual_docker_egress \
  --docker-socket /absolute/path/to/local/docker.sock \
  --output /absolute/path/to/new/private-http-evidence
```

It creates two labelled, bounded synthetic Docker servers and verifies each
exact container ID and local port. A test-only Python object admits only the
one owned endpoint through the same literal-pin connection path; ordinary
configuration cannot enable this exception. A host resolver sentinel fails the
real proof if runtime libc DNS is called.
Actual Chromium navigates, fetches a subresource, edits pixels, exports its DOM,
refuses forbidden/background channels and redirects, and closes accepted slow
HTTP sockets before both pause and takeover acknowledgements. Original unknown
action IDs remain reconcilable; stale epochs fail. All owned containers and the
image are removed by exact identity. This proves local controlled HTTP; it does
not establish a public HTTPS interoperability, remote platform, cookie login,
redirect, manual human-input or general browsing capability.

The separate owned TLS proof runs with:

```sh
python -m scripts.verify_visual_docker_tls \
  --docker-socket /absolute/path/to/local/docker.sock \
  --output /absolute/path/to/new/private-tls-evidence
```

It creates a temporary CA and two owned certificate/server fixtures. Normal
platform trust must refuse that CA; a verifier-only SSLContext trusts it while
retaining normal verification flags, hostname checks and required certificate
validation. A leaf with the wrong SAN must still fail. The matching leaf enables
the actual browser edit/export journey over TLS, retaining original Host and
SNI while connecting to the exact fixture pin. Stop must close its accepted TLS
socket and join owned child borrowers before acknowledgement. The test-only TLS
origin derives from its unique Docker ownership label and cannot be configured
through normal settings. Production code has no TLS bypass, custom trust or
certificate option. This measures owned HTTPS behavior, not public HTTPS
interoperability.
