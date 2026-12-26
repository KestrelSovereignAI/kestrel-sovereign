---
type: Security Guide
title: Phoenix Trace Custody
description: Private placement, creation, migration, and recovery rules for the host-supervised Phoenix trace store.
status: active
owner: security
canonical: true
privacy: public
---

# Phoenix trace custody

Phoenix stores observability data that can contain user prompts, model outputs,
tool inputs and results, provider metadata, and exception details. Kestrel treats
the complete Phoenix working directory as sensitive host data rather than
source-tree output.

## Storage resolution

Kestrel resolves the working directory in this order:

1. `KESTREL_PHOENIX_WORKING_DIR`, when explicitly set;
2. `<KESTREL_HOME>/host-data/phoenix`, when `KESTREL_HOME` is explicitly set;
3. `~/.kestrel/host-data/phoenix` otherwise.

The default intentionally does not use marker discovery or the current source
checkout. Launching Kestrel from a clone must not make that clone a trace-data
root. Set `KESTREL_HOME` or `KESTREL_PHOENIX_WORKING_DIR` when an operator wants
an explicit data volume.

## Creation and startup gate

Before Kestrel starts the local Phoenix collector, the supervisor performs a
custody preflight:

- the host-data and Phoenix directories must be real directories, never links,
  and are created or restricted to mode `0700`;
- every existing directory below the store is restricted to `0700`;
- every existing regular file is restricted to `0600`;
- symbolic links, multiply linked files, and special files fail closed;
- `phoenix.log` and `phoenix.pid` are opened without following links and made
  `0600` before data is written, and `phoenix.pid` is read without blocking,
  so a FIFO planted there is refused rather than hanging the boot; and
- the Phoenix child starts with `umask 077`, so `phoenix.db`, `-wal`, `-shm`,
  temporary files, and future child-created files are private from their first
  inode.

If the preflight cannot establish custody, Kestrel does not start Phoenix and
leaves `/phoenix` returning `503`. An operator-supplied OTLP endpoint is not
changed.

## Port ownership

A collector belongs to a host only because that host process spawned it.
Occupying the configured port proves nothing, and neither does a PID record:
every host defaults to the same ports (`KESTREL_PHOENIX_PORT`, default `6006`,
and `KESTREL_PHOENIX_GRPC_PORT`, default `4317`), and a PID can be reused.

### Handle-only ownership

Kestrel supervises exactly one process: the Phoenix child it spawned in the
current host process, held through its own process handle. While that handle
reports the child running, the child has not been reaped, so the kernel cannot
give its PID to another process. The child is stopped through that handle and
nothing else is ever signalled. Kestrel never adopts, proxies to, or signals a
process it found through `phoenix.pid` or the operating system's listener
table.

The handle pins the PID only while nothing reaps the child behind the
supervisor's back, so every poll, signal and reap of it, and every change of
the handle itself, goes through one lock in the supervisor. Python's
`Popen.send_signal` polls and then signals without holding its own lock across
both, so another thread's reap in between could otherwise free the PID before
the signal (bpo-38630). Under the supervisor's lock the startup worker, the
event loop's ownership checks and shutdown cannot interleave that way. The PID
the ownership check reads always comes from the live handle, never from a
stored record. Two assumptions remain:

- nothing else in the process reaps children generically (`waitpid(-1)`,
  `os.wait()`, or a child watcher that waits for any child). The Kestrel
  package contains none; third-party libraries are not audited;
- the kernel does not auto-reap children. If `SIGCHLD` is ignored, Kestrel
  refuses to spawn Phoenix. The equivalent `SA_NOCLDWAIT` flag cannot be read
  from Python and is not checked.

### At boot

Kestrel checks two things twice: in the host lifespan before the custody
preflight, and again in the background start just before launching. It fails
closed if either is not clear. Nothing exports to the collector either way
(see *No export to this host's collector* below):

- **The PID record.** `phoenix.pid` holds the last child's `pid`,
  `started_at`, `root`, `port`, `grpc_port` and, where the kernel provides one,
  its `birth_id`. That is Linux's boot-relative start tick count or the
  kernel's unique process ID on macOS. The record is written to a private
  staging file and renamed into place. It is discarded only when the shared
  rule (`ProcessManager.identify_recorded_process`, using the birth identity
  where available) proves it stale: nothing runs as its PID, or what does
  belongs to another process lifetime. Anything else is refused as a possible
  **orphan** of an earlier run, including a matching live process, a
  pre-ownership bare PID, a PID the operating system will not describe, and a
  record that is unreadable, malformed or linked. The refusal names the PID and
  the record to remove once the operator has confirmed what it is and stopped
  it.
- **The ports.** Both configured ports must be free. Any holder the listener
  table names is refused as a **collision**, as is a port that a bind attempt
  on `127.0.0.1` or `0.0.0.0` finds taken. The listener table only supplies
  PIDs for the message; it is never ownership evidence. Kestrel never connects
  to a port to find out who holds it.

On a refusal, Kestrel logs the reason, does not spawn, does not signal
anything, and leaves `/phoenix` returning `503`. `/health/detailed` reports the
specific reason under `tracing.disabled_reason`: the record or port it found,
and the PID holding it where the listener table names one.

**Lost behaviour: automatic orphan cleanup.** Earlier releases adopted a
still-serving child left by a hard-killed host, and stopped a hung one, so
tracing came back on its own after a crash (#2589). That cleanup is gone: it
signalled processes identified only by a PID record and a listener table,
which can name the wrong process (PID reuse, or a shared listening socket
attributed to one owner). A birth identity and a dead former host do not make
a later signal by PID safe either, so after a hard kill tracing stays disabled
until the operator recovers it (rv-4668-1). A graceful stop removes the
record, so ordinary restarts are unaffected. A Phoenix still serving the
legacy store is likewise never stopped automatically.

**Recovery after a refusal.** Verify independently what the named PID is,
which host started it, and which store it serves. Leave a live peer, or a
process whose owner you cannot establish, alone: give this host its own
`KESTREL_PHOENIX_PORT` and `KESTREL_PHOENIX_GRPC_PORT`, or set
`KESTREL_PHOENIX_ENABLED=0`. Only for a confirmed orphan of this host: stop it
through your usual process controls, confirm that it has exited and that both
ports are free, then remove `phoenix.pid` if it is still present and unchanged
(a stale record is also discarded on its own), and restart Kestrel. Never stop
whatever PID the record contains without that check, and never remove a record
another host has since written. A launcher that stops Phoenix when the host
dies is tracked in #4677.

### No export to this host's collector

Nothing exports traces to this host's Phoenix (#4668, ruling rv-4668-1). An
exporter holds a bare URL such as `http://127.0.0.1:6006`, not an owner.
Whoever holds that port when a span is sent receives it: another host that won
the port during this host's startup, or a process that binds it after this
host's child exits. Changing the environment later cannot recall an endpoint
already copied into an agent, or a span already sent. Kestrel still defaults
`KESTREL_OTEL_PROJECT` to `kestrel-fleet`, because a project names no
destination.

**An endpoint naming this host's ports is withheld.** Kestrel removes
`OTEL_EXPORTER_OTLP_ENDPOINT` and `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` when
either names this machine (`localhost`, a loopback address, or `0.0.0.0` /
`::`) at this host's `KESTREL_PHOENIX_PORT` or `KESTREL_PHOENIX_GRPC_PORT`,
whoever set it. It does so in two places: the host's own environment, at
Phoenix setup and before any tracer or agent reads it, whether or not this host
supervises Phoenix; and every environment the launcher builds for a child,
which is how `kestrel start` and `kestrel restart` start the host and how the
host starts its agents. Older hosts set exactly such an endpoint in their own
environment, and a coordinator restart hands that environment to the new host,
where it would otherwise look like an operator's choice. A warning names the
variable, never its value. A name that only resolves to this machine is not
recognised, because nothing is resolved.

**An endpoint naming another collector is kept.** Kestrel neither changes nor
withdraws it, and none of the checks below govern it. That includes a port on
this machine that is not this host's: two hosts on one machine with separate
ports can still send one host's spans to the other's collector if an operator
points them there.

**Coverage cost.** Unless the operator names another collector, Phoenix
records no traces at all: not the host's, not the agents' started at boot, and
not those started later. `/health/detailed` reports `tracing.otlp_export` as
`"operator-configured"` (an endpoint naming another collector; the URL is not
shown), `"off: withheld an endpoint naming this host's own Phoenix ports
(#4668)"`, or `"off: set OTEL_EXPORTER_OTLP_ENDPOINT to a collector other than
this host's Phoenix to export (#4668)"`. With no endpoint, nothing exports: the
Kestrel SDK builds no exporter without one, even when
`KESTREL_TRACING_ENABLED=1`.

**What would restore export to this collector safely** (#4676): an
authenticated relay on an endpoint the host itself holds. It would admit only
this host's senders, forward only to this host's own child, and drop spans,
including queued retries, once that proof is lost. A boolean check followed by
a fresh connection to a reusable address is not enough.

### After startup

The `/phoenix` proxy, the embed-session mint, the startup health wait and
`/health/detailed` forward or probe only while the spawned child (or a
descendant) holds **both** of its listeners: one on exactly `127.0.0.1:<port>`
(HTTP) and one on `<grpc_port>` (Phoenix binds gRPC on the IPv6 wildcard `[::]`
itself, in the 17.7 and 20.23 releases checked, so any address the child holds
there counts; whether that exposes the receiver beyond this machine is #4681). A split bind, where another process won one of the two ports, is
not ownership. The child's exit is seen on the next check, and a verdict for a
running child is cached for one second. If the check fails, the proxy returns
`503` ("Phoenix not served by this host") without contacting the port.
Shutdown removes `phoenix.pid` only when this host wrote it and it still names
this host's child; a record another host on the same store wrote over it
stays. A stale record is likewise deleted only while it is still the one
judged stale; if it changed meanwhile, the spawn is refused.

When the startup budget (180 s) runs out before the child holds both ports,
the disabled reason names every port the listener table shows held by another
process, so a collision or split bind reads differently from a slow first
boot. That check is fresh, never the cached verdict, and the child and its
descendants never count as another holder. A slow first boot keeps
supervising: the reason clears itself once the child holds both ports.

### Running two hosts on one machine

Give each host its own `KESTREL_HOME` (or `KESTREL_PHOENIX_WORKING_DIR`)
**and** its own `KESTREL_PHOENIX_PORT` and `KESTREL_PHOENIX_GRPC_PORT`, or
disable tracing on one with `KESTREL_PHOENIX_ENABLED=0`. Also make sure the
second host does not inherit an `OTEL_EXPORTER_OTLP_ENDPOINT` naming the first
host's ports from its shell or `.env` files: only an endpoint naming a host's
own ports is withheld, so one naming the other host's ports is kept and these
checks do not govern it.

### Limits

These checks do not give exclusive ownership of the ports.

- **Check-to-connect.** Every check is followed by a separate connection.
  Between them the child can exit and another process bind the port, before
  the health probe, a proxied request, or within the one-second cache. "Not
  contacted" means "not contacted once a check has seen the change". This
  concerns the proxy and health checks only; nothing exports automatically.
- **Shared listening sockets.** The check shows that the child holds a
  listening socket on the address. It does not show that no other process
  holds the same socket, for instance through descriptor passing.
- **What the bind probe proves.** Expected from kernel bind semantics, but not
  verified by a live run here. On Linux, a bind fails while any socket listens
  on the same port on that or the wildcard address, unless both opted into
  `SO_REUSEPORT`. On macOS and the BSDs, an exact-address bind fails without
  `SO_REUSEPORT`, but a loopback bind can coexist with a wildcard listener
  under `SO_REUSEADDR`, which is why the wildcard address is probed too. On
  Windows, `SO_EXCLUSIVEADDRUSE` is expected to refuse any existing binding.
  IPv6-only and dual-stack (`[::]`) holders are not probed.
- **The collision check matches by port.** Any listener on a configured port,
  on any address, refuses the boot, including an unrelated OpenTelemetry
  collector on 4317. That fails closed; narrowing it is #4680.
- **Only the child is signalled.** A descendant that outlives the child and
  keeps a port makes later starts refuse until the operator stops it (#4679).
- **The ownership check runs on the event loop.** The proxy and the
  reachability check read the child's descendants and sockets synchronously,
  at most once a second per supervisor (#4678).
- **Staleness without birth identity.** Where the kernel provides no birth
  identity (Windows, or a PID namespace whose `/proc` is not its own), a
  record whose PID was reused within the shared 0.05 s start-time tolerance
  looks like a live orphan and is refused. That fails closed: it never causes
  a signal or an adoption. The birth-identity check itself is never attempted
  there, because its absence probe, `os.kill(pid, 0)`, would terminate the
  process on Windows.
- **Per store.** Two hosts configured with the same trace store share one
  record.

For the proxy and health checks, a guarantee across the check-to-connect
window needs the endpoint to authenticate the collector, or a listening socket
the host creates and the child inherits, so the port cannot change hands while
the host lives. Neither is implemented; both need Phoenix-side support to be
confirmed first.

## Legacy source-checkout migration

Older releases wrote to `<project_dir>/phoenix`. On first startup with the new
default, Kestrel detects that store and restricts it in place before attempting
migration. Migration proceeds only when:

- no live PID is recorded in the legacy store; and
- the new destination does not already contain a separate store.

On one filesystem the secured directory is renamed atomically. Across
filesystems Kestrel copies a stopped store through a private staging directory,
validates the destination modes, publishes it, and removes the old copy only
after the destination succeeds.

If both old and new stores exist, Kestrel will not guess which SQLite history is
authoritative or merge live databases. Stop Kestrel, back up both directories,
inspect them through an operator-controlled process, move the non-authoritative
directory aside, and restart. If the legacy PID is still live, stop that process
before restarting. Kestrel never stops a Phoenix that serves the legacy store:
while one holds a configured port, the collision check above refuses the boot
before any storage step, so the legacy store is neither migrated nor touched,
and the refusal names it. Once the operator has confirmed and stopped that
writer, the next start migrates it through the path above. The startup error
reports the resolved paths and the exact reason tracing stayed disabled.

The repository `/phoenix/` ignore rule is defense in depth for old or manually
configured checkouts. Ignore rules do not establish privacy; the custody
preflight and child umask are the security controls.
